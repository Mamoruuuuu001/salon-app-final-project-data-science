"""Front-Desk Checkout Assistant (Streamlit)

Run:  streamlit run app.py
Needs the files in outputs/ produced by notebooks 01-03.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from salon_utils import SERVICE_CATEGORY  # noqa: E402

OUT = ROOT / "outputs"
st.set_page_config(page_title="Checkout Assistant", page_icon="💆", layout="wide")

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

# ----------------------------------------------------------------------------
# Talking-point building blocks (matched strictly to the 6 k=6 model personas)
# ----------------------------------------------------------------------------
BENEFIT = {
    "Classic Facials": "your skin is freshly cleansed and hydrated",
    "Machine & Luxe Therapies": "your skin has just been stimulated by the machine treatment and needs extra repair and protection",
    "Body Slimming & Massage": "your body has been worked deeply today",
    "TCM & Holistic": "your body is relaxed and your circulation is boosted",
    "Other Services": "you've just been pampered",
}
PRODUCT_ROLE = [
    ("MASK", "a weekly mask keeps that just-out-of-the-salon glow going between visits"),
    ("SPF", "daily sun protection is essential so the results are not undone by UV"),
    ("SUN", "daily sun protection is essential so the results are not undone by UV"),
    ("EYE", "a targeted eye product carries the lifting and de-puffing effect into your daily routine"),
    ("CLEANS", "the right cleanser keeps pores clear so your next treatment works even better"),
    ("TON", "a balancing toner locks in hydration and preps the skin for your serum"),
    ("CONCENTRATE", "a repair concentrate speeds up recovery and boosts results at home"),
    ("SERUM", "a serum continues the active treatment at home"),
    ("AMPOULE", "a hyaluronic ampoule keeps the skin plumped and hydrated after the session"),
    ("CREAM", "a treatment cream seals in the actives so results last longer"),
    ("OIL", "a few drops of this oil extend today's relaxation and calm the skin"),
    ("SET", "the set gives you a complete at-home routine that matches today's treatment"),
]
PERSONA_HOOK = {
    "Machine & Laser Devotees": "To protect your investment in machine treatments, home care makes every session last longer.",
    "Classic Facial Loyalists": "It's the same line we used on you today, so your skin already knows it.",
    "Body Slimming Package Regulars": "Many of our slimming members add this as a simple first step into home care.",
    "TCM Wellness Seekers": "It fits nicely into a gentle, holistic routine at home.",
    "Promo-Driven Bargain Seekers": "We can check today's member promotion or a bundle price for you.",
    "Retail-Only Product Shoppers": "It pairs well with the products you already use from us.",
}
PRICE_SENSITIVE = {"Body Slimming Package Regulars", "Promo-Driven Bargain Seekers", "TCM Wellness Seekers"}
PREMIUM = {"Machine & Laser Devotees", "Classic Facial Loyalists", "Retail-Only Product Shoppers"}


def role_of(product):
    p = product.upper()
    for key, txt in PRODUCT_ROLE:
        if key in p:
            return txt
    return "it continues today's results at home"


def talking_point(services, product, persona):
    cats = [SERVICE_CATEGORY.get(s, "Other Services") for s in services]
    main_cat = max(set(cats), key=cats.count)
    svc_txt = " and ".join(services[:2])
    hook = PERSONA_HOOK.get(persona, "")
    return (f"“After your {svc_txt}, {BENEFIT[main_cat]}. That's why I'd suggest the **{product}**: "
            f"{role_of(product)}. {hook}”")


def strength(z):
    if z >= 0.8:
        return "🟢 Strong"
    if z >= 0.5:
        return "🟡 Moderate"
    return "⚪ Mild"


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
st.title("💆 Front-Desk Checkout Assistant")
st.caption("Suggests the take-home product most likely to be bought after today's treatment. "
           "Based on 2021–2025 POS visits (active stock, BH-significant & temporally checked rules). "
           "Clients are identified by anonymised Customer Code only.")

with st.sidebar:
    st.header("1. Client")
    qp = st.query_params  # allows deep links such as ?code=CS00004&services=Picojoie Laser
    code = st.text_input("Customer Code (optional)", value=qp.get("code", ""), placeholder="e.g. CS00004").strip().upper()
    auto_persona, tier, recency_days = None, None, None
    if code:
        m = seg[seg["CustomerCode"].str.upper() == code]
        if len(m):
            row0 = m.iloc[0]
            auto_persona, tier, recency_days = row0["Persona"], row0["RFM_Tier"], int(row0["Recency"])
            st.success(f"**{auto_persona}**\n\nValue tier: **{tier}** · {int(row0['Frequency'])} visits · last visit {recency_days}d ago")
        else:
            st.info("New or unknown code. Pick a persona below.")
    opts = ["(unknown)"] + PERSONAS
    persona = st.selectbox("Client persona", opts, index=opts.index(auto_persona) if auto_persona in opts else 0,
                           help="Behavioural persona from the KMeans segmentation (k=6). Leave as (unknown) for walk-ins.")
    st.header("2. Today's treatment(s)")
    default_svc = [x for x in qp.get("services", "Picojoie Laser").split(",") if x in svc_counts.index]
    services = st.multiselect("Completed service(s)", list(svc_counts.index), default=default_svc)
    top_n = st.slider("How many suggestions", 1, 5, 3)

if not services:
    st.warning("Select at least one completed treatment in the sidebar.")
    st.stop()

if tier == "At-Risk Regulars":
    st.error("⚠️ **At-Risk Regular**: this client used to visit often (>1 year since last recorded visit). "
             "Offer the win-back add-on voucher and book the next appointment before they leave.")
elif tier == "Champions":
    st.success("⭐ **Champion client** (active within 180 days): thank them and mention the loyalty perks.")

recs = recommend(services, persona, top_n)
st.subheader("Recommended take-home products")
if recs.empty:
    st.info("No reliable cross-sell pattern for this treatment yet (for example, body-slimming visits rarely lead to retail). "
            "Focus on booking the next session instead.")
else:
    if len(recs) < top_n:
        st.caption(f"Only {len(recs)} active product(s) meet the significance and validation guards for this treatment.")
    cols = st.columns(len(recs))
    for col, (_, r) in zip(cols, recs.iterrows()):
        with col:
            with st.container(border=True):
                st.markdown(f"#### {r['Recommend']}")
                st.markdown(f"**MYR {r['price']:,.0f}**" if pd.notna(r["price"]) else "Price: see counter")
                a, b = st.columns(2)
                a.metric("Lift", f"{r['lift']:.1f}x",
                         help="How many times more likely visits with this treatment (or category) are to include this product, compared with an average treatment visit.")
                b.metric("Confidence", f"{r['confidence']:.1%}",
                         help="Share of past visits with this treatment (or category) that included this product.")
                st.markdown(f"Strength (Zhang): **{strength(r['zhangs_metric'])}** ({r['zhangs_metric']:.2f})")
                w_txt = f" · 95% floor {r['wilson_conf']:.1%}" if "wilson_conf" in r and pd.notna(r["wilson_conf"]) else ""
                if r["source"].startswith("Category"):
                    st.caption(
                        f"Visits in the *{r['If client had']}* category were **{r['lift']:.1f}x** more likely to include this "
                        f"({r['source']} · {int(r['count'])} category visits across {int(r['clients'])} clients, "
                        f"{int(r['exact_count'])} after *{' / '.join(services)}*{w_txt})."
                    )
                else:
                    v_badge = " · ✅ Held in 80/20 test" if str(r.get("val_status", "")).startswith(("Confirmed", "Directional")) else ""
                    st.caption(
                        f"Visits with *{r['If client had']}* were **{r['lift']:.1f}x** more likely to include this "
                        f"(Product rule · {int(r['count'])} past visits across {int(r['clients'])} clients{w_txt}{v_badge})."
                    )
                st.markdown("**💬 Say this:**")
                st.markdown(talking_point(services, r["Recommend"], persona))

# Service upgrade / next booking
u = upg[upg["ante"].map(lambda a: a <= frozenset(services))]
u = u[~u["Recommend"].isin(services)].sort_values("score", ascending=False).drop_duplicates("Recommend").head(2)
if len(u):
    st.subheader("Suggest for the next booking")
    for _, r in u.iterrows():
        st.markdown(f"- **{r['Recommend']}**: {r['confidence']:.0%} of past visits with *{r['If client had']}* also included it "
                    f"(Lift {r['lift']:.1f}x).")

with st.expander("ℹ️ What do these numbers mean? (for front-desk staff)"):
    st.markdown("""
* **Lift**: *"How much does today's treatment raise the chance of buying this?"* A Lift of **3x** means visits
  with this treatment included the product three times as often as an average treatment visit. Rules are filtered for statistical significance (Fisher's exact test, FDR *q* < 0.05) and Lift > 1.2.
* **Confidence (& 95% floor)**: *"How often does it actually happen per visit?"* 4.0% means 1 in 25 past visits with this
  treatment included the product. Ranking uses the **Wilson 95% lower bound** and smoothed Lift so rare 4-visit flukes cannot outrank proven pairings.
* **Strength (Zhang's metric)**: from −1 to +1. Close to +1 means the product is bought **almost only**
  together with this treatment, so it is a natural pairing and not just a popular product.
* **Temporal & active-stock guard**: discontinued products (zero sales in the last 4 quarters) and rules that failed to repeat in recent unseen visits are automatically excluded. When a treatment has few product-level rules, we fall back to validated category patterns (*test count ≥ 2, Lift > 1.2*).
""")
