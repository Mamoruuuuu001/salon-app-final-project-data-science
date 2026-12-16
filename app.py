"""Front-Desk Checkout Assistant (Streamlit)

Run:  streamlit run app.py
Needs the files in outputs/ produced by notebooks 01-03.
"""
from datetime import timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import app_ui as ui  # noqa: E402
from salon_utils import SERVICE_CATEGORY  # noqa: E402

OUT = ROOT / "outputs"
st.set_page_config(page_title="Checkout Assistant", page_icon=str(ROOT / "assets" / "favicon.svg"), layout="wide")

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data
def load():
    rules = pd.read_csv(OUT / "rules_service_retail.csv")
    upg = pd.read_csv(OUT / "rules_service_service.csv")
    val = pd.read_csv(OUT / "temporal_validation_rules.csv")

    # Filter out discontinued/inactive products (e.g. 2023 limited-edition sets)
    if "active_product" in rules.columns:
        rules = rules[rules["active_product"].astype(bool)].copy()

    # Apply 80/20 temporal validation guards to product & upgrade rules:
    # exclude rules that weakened below Lift 1.2 or failed to repeat across >= 10 unseen test visits.
    sr_val = val[val["kind"] == "Service -> Retail"]
    stale_sr = set(
        sr_val.loc[
            (sr_val["status"] == "Weakened (lift <= 1.2)")
            | ((sr_val["status"] == "Not repeated in test") & (sr_val["test_antecedent_visits"] >= 10)),
            ["If client had", "Recommend"],
        ].itertuples(index=False, name=None)
    )
    rules = rules[[(a, b) not in stale_sr for a, b in zip(rules["If client had"], rules["Recommend"])]].copy()
    val_status = sr_val.set_index(["If client had", "Recommend"])["status"].to_dict()
    rules["val_status"] = [val_status.get((a, b), "Full history") for a, b in zip(rules["If client had"], rules["Recommend"])]
    val_mult = np.select(
        [rules["val_status"].str.startswith("Confirmed"), rules["val_status"].str.startswith("Directional")],
        [1.35, 1.15],
        default=1.0,
    )
    rules["score"] = rules["score"] * val_mult

    ss_val = val[val["kind"] == "Service -> Service"]
    weak_ss = set(
        ss_val.loc[ss_val["status"] == "Weakened (lift <= 1.2)", ["If client had", "Recommend"]]
              .itertuples(index=False, name=None)
    )
    upg = upg[[(a, b) not in weak_ss for a, b in zip(upg["If client had"], upg["Recommend"])]].copy()

    # Only use category pairings that held up with >= 2 test visits in the 80/20 temporal validation (Phase 3).
    cv = pd.read_csv(OUT / "temporal_validation_categories.csv")
    ok = set(zip(cv.loc[cv["validated"], "Treatment category"], cv.loc[cv["validated"], "Product line"]))
    cat_prod = pd.read_csv(OUT / "rules_category_products.csv")
    if "active_product" in cat_prod.columns:
        cat_prod = cat_prod[cat_prod["active_product"].astype(bool)].copy()
    cat_prod = cat_prod[[(a, b) in ok for a, b in zip(cat_prod["If client had"], cat_prod["Product line"])]]
    cat_prod = cat_prod[cat_prod["Product line"] != "Other Skin Care"]  # catch-all bucket, not a real product line

    # Visits where each exact treatment and each product were bought together (service visits only)
    sess = pd.read_pickle(OUT / "sessions.pkl")
    pair = {}
    for items in sess.loc[sess["HasService"], "Items"]:
        sv = [i[3:] for i in items if i.startswith("S: ")]
        for pr in (i[3:] for i in items if i.startswith("R: ")):
            for x in sv:
                pair[(x, pr)] = pair.get((x, pr), 0) + 1

    prices = pd.read_csv(OUT / "product_prices.csv")
    aff = pd.read_csv(OUT / "persona_product_affinity.csv")
    seg = pd.read_csv(OUT / "client_segments.csv")
    lines = pd.read_pickle(OUT / "clean_lines.pkl")
    svc_counts = lines[lines["ServiceGroup"].notna() & (lines["ServiceGroup"] != "Package / Promo Bundle")]["ServiceGroup"].value_counts()
    for df in (rules, upg):
        df["ante"] = df["If client had"].str.split(" + ", regex=False).map(frozenset)
    return rules, upg, cat_prod, prices, aff, seg, svc_counts, pair


rules, upg, cat_prod, prices, aff, seg, svc_counts, pair = load()
price_of = prices.set_index("ProductName")["price"].to_dict()
PERSONAS = sorted(seg["Persona"].unique())

# Personas that lean towards lower or higher prices (used for ranking)
PRICE_SENSITIVE = {"Body Slimming Package Regulars", "Promo-Driven Bargain Seekers", "TCM Wellness Seekers"}
PREMIUM = {"Machine & Laser Devotees", "Classic Facial Loyalists", "Retail-Only Product Shoppers"}


@st.cache_data
def last_day():
    """The last day in the sales data. Client recency is counted from the day after it."""
    return pd.read_pickle(OUT / "sessions.pkl")["VisitDate"].max()


@st.cache_data
def popular_product():
    """The product bought in the most visits during the last 12 months of data."""
    sess = pd.read_pickle(OUT / "sessions.pkl")
    recent = sess[sess["VisitDate"] > last_day() - pd.DateOffset(months=12)]
    items = recent["Items"].explode().dropna()
    return items[items.str.startswith("R: ")].value_counts().index[0][3:]


# ----------------------------------------------------------------------------
# Recommendation engine
# ----------------------------------------------------------------------------
def recommend(selected, persona, top_n=3):
    sel = frozenset(selected)
    hits = rules[rules["ante"].map(lambda a: a <= sel)].copy()
    hits["source"] = "Product rule"
    hits["exact_count"] = hits["count"]
    # Category fallback: active products from a validated treatment-category -> product-line pattern
    # that were bought in visits with that treatment category AND at least once after today's exact treatment.
    cats = {SERVICE_CATEGORY.get(s, "Other Services") for s in selected}
    fb = cat_prod[cat_prod["If client had"].isin(cats)].copy()
    fb["exact_count"] = [max(pair.get((s, p), 0) for s in selected) for p in fb["Recommend"]]
    fb = fb[fb["exact_count"] >= 1].copy()
    fb["score"] = fb["score"] * 0.5
    fb["val_status"] = "Category validated"
    fb["source"] = "Category pattern (" + fb["Product line"] + ")"
    allr = pd.concat([hits, fb], ignore_index=True)
    if allr.empty:
        return allr
    allr = allr.sort_values("score", ascending=False).drop_duplicates("Recommend")
    allr["price"] = allr["Recommend"].map(price_of)
    # Persona tailoring
    if persona and persona != "(unknown)":
        share = aff[aff["Persona"] == persona].set_index("ProductName")["persona_share"]
        allr["persona_share"] = allr["Recommend"].map(share).fillna(0)
        med = prices["price"].median()
        adj = 1 + 3 * allr["persona_share"]
        if persona in PRICE_SENSITIVE:
            adj *= np.where(allr["price"] <= med, 1.3, 0.85)
        elif persona in PREMIUM:
            adj *= np.where(allr["price"] > med, 1.2, 1.0)
        allr["final_score"] = allr["score"] * adj
    else:
        allr["persona_share"] = 0.0
        allr["final_score"] = allr["score"]
    return allr.sort_values("final_score", ascending=False).head(top_n)


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
NOT_SURE = "Not sure"
ALL_TREATMENTS = list(svc_counts.index)  # most common first
COMMON, MORE = ALL_TREATMENTS[:6], ALL_TREATMENTS[6:]
CODES = set(seg["CustomerCode"])
state = st.session_state


def clear_treatments():
    state["common"], state["more"] = [], []


def on_code_change():
    """A different client means different treatments: drop the old ones, keep any clicked just now."""
    new = ui.find_code(state["code"], CODES)
    if state["client"] and new != state["client"]:
        for key in ("common", "more"):
            state[key] = [t for t in state[key] or [] if t not in state["last_services"]]
    state["client"] = new


def next_client():
    clear_treatments()
    state["code"], state["client"], state["persona"] = "", None, NOT_SURE
    st.query_params.clear()


if "client" not in state:  # first run; links such as ?code=CS00004&services=Picojoie Laser fill the page in
    linked = st.query_params.get("services", "").split(",")
    state["code"] = st.query_params.get("code", "")
    state["client"] = ui.find_code(state["code"], CODES)
    state["common"] = [t for t in COMMON if t in linked]
    state["more"] = [t for t in MORE if t in linked]

st.html(ui.page_css())
left, right = st.columns([5, 1], vertical_alignment="center")
left.html(ui.page_title("Checkout Assistant"))
right.button("Next client", key="next_client", on_click=next_client, width="stretch")

left, right = st.columns([1, 3], gap="large")
with left:
    st.text_input("Customer code (optional)", key="code", placeholder="e.g. CS00004 or just 4", on_change=on_code_change)
    client = state["client"]
    if client:
        row = seg[seg["CustomerCode"] == client].iloc[0]
        persona = row["Persona"]
    else:
        if state["code"].strip():
            st.warning("We can't find this code. Check the number, or carry on without it.")
        picked = st.selectbox("Client persona (optional)", [NOT_SURE] + PERSONAS, key="persona")
        persona = None if picked == NOT_SURE else picked
with right:
    common = st.pills("What treatment did they have today?", COMMON, selection_mode="multi", key="common", wrap=True)
    more = st.multiselect("More treatments", MORE, key="more", placeholder="More treatments (click or type to search)",
                          label_visibility="collapsed")
services = list(common or []) + list(more or [])
state["last_services"] = services

if client:
    last_visit = last_day().date() - timedelta(days=int(row["Recency"]) - 1)
    st.html(ui.client_bar(row["RFM_Tier"], persona, int(row["Frequency"]), last_visit))


def out_of_100(confidence):
    return max(1, round(confidence * 100))


def scores_of(r):
    return {"lift": r["lift"], "confidence": r["confidence"], "zhang": r["zhangs_metric"]}


ZHANG_MEANING = "How closely the two go together. 1 is the strongest."


def product_card(r, first):
    had = r["If client had"].replace(" + ", " and ")
    if r["source"] == "Product rule":
        after = f"visits with {had}"
        basis = f"Based on {int(r['count'])} past visits where this was bought with {had}."
        if str(r["val_status"]).startswith(("Confirmed", "Directional")):
            basis += " It also held up in the 80/20 check."
    else:
        after = "visits with similar treatments"
        basis = (f"Based on {int(r['count'])} past visits where this was bought with similar treatments, "
                 f"{int(r['exact_count'])} of them with today's treatment.")
    return ui.score_card(
        title=r["Recommend"], price=float(r["price"]), script=ui.product_script(r["Recommend"], persona, first),
        scores=scores_of(r),
        meanings={"lift": f"Bought {r['lift']:.1f} times as often as in an average treatment visit.",
                  "confidence": f"Bought in about {out_of_100(r['confidence'])} of every 100 {after}.",
                  "zhang": ZHANG_MEANING},
        basis=f"{basis} Confidence 95% floor: {r['wilson_conf']:.1%}.",
        tag=("star", "Suggest this first") if first else None)


def booking_card(r, first):
    had = r["If client had"].replace(" + ", " and ")
    return ui.score_card(
        title=r["Recommend"], price=None, script=ui.booking_script(r["Recommend"], services), scores=scores_of(r),
        meanings={"lift": f"Had together {r['lift']:.1f} times as often as you would expect.",
                  "confidence": f"About {out_of_100(r['confidence'])} of every 100 visits with {had} included it.",
                  "zhang": ZHANG_MEANING},
        basis=f"Based on {int(r['count'])} past visits with both. Confidence 95% floor: {r['wilson_conf']:.1%}.",
        tag=("star", "Do this first") if first else None, icon="calendar")


if not services:
    st.html(ui.empty_state("Choose today's treatment above to see what to suggest."))
else:
    recs = recommend(services, persona or "(unknown)", 3)
    if len(recs):
        st.html(ui.heading("Suggest these products"))
        st.html("".join(product_card(r, i == 0) for i, (_, r) in enumerate(recs.iterrows())))

    # Next booking: treatments that past clients combined with today's
    u = upg[upg["ante"].map(lambda a: a <= frozenset(services))]
    u = u[~u["Recommend"].isin(services)].sort_values("score", ascending=False).drop_duplicates("Recommend").head(2)
    if len(u):
        st.html(ui.heading("Book their next visit"))
        st.html("".join(booking_card(r, i == 0 and recs.empty) for i, (_, r) in enumerate(u.iterrows())))
    elif recs.empty:
        st.html(ui.heading("Book their next visit"))
        st.html(ui.plain_card(services[0], None, ui.booking_script(services[0], services),
                              tag=("star", "Do this first"), icon="calendar"))

    if recs.empty:
        popular = popular_product()
        st.html(ui.heading("You can also mention"))
        st.html(ui.plain_card(popular, float(price_of.get(popular, np.nan)), ui.POPULAR_SCRIPT,
                              note="This is the salon's best seller. It isn't matched to today's treatment, so it has no scores.",
                              tag=("heart", "Popular with clients")))

with st.expander("How these suggestions work"):
    st.markdown(f"""
**High, Medium and Low** compare a suggestion with the app's other suggestions. Most visits include no product at all,
so even a High confidence is a small number.

| | High | Medium | Low |
|---|---|---|---|
| Lift | 4x or more | 2x to under 4x | under 2x |
| Confidence | 4% or more | 2% to under 4% | under 2% |
| Zhang score | 0.8 or more | 0.5 to under 0.8 | under 0.5 |

**For analysts**
* **Lift** compares how often a product is bought with this treatment and in an average treatment visit. Rules need Lift > 1.2 and
  Fisher's exact test with FDR *q* < 0.05.
* **Confidence** is the share of past visits with this treatment that included the product. Ranking uses the **Wilson 95% lower
  bound** and a smoothed Lift, so a rare pairing seen only a few times can't outrank a proven one.
* **Zhang's metric** runs from −1 to +1. Close to +1 means the product is bought almost only with this treatment.
* **80/20 check and active stock:** products with no sales in the last 4 quarters, and rules that failed to repeat in later visits,
  are left out. When a treatment has few product rules, the app uses checked patterns from similar treatments.
* Client details and dates come from sales records up to {last_day():%d %b %Y}. Clients are identified by customer code only.
""")
st.html('<div class="ca-credit">Icons: <a href="https://arcticons.com/" target="_blank">Arcticons</a>, '
        '<a href="https://creativecommons.org/licenses/by-sa/4.0/" target="_blank">CC BY-SA 4.0</a>, with thicker lines.</div>')
