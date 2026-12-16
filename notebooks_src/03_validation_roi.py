# %% [markdown]
# # Phase 3: Temporal Validation & Incremental Revenue Simulation
# 1. **Chronological holdout (80/20) + 3-fold expanding-window validation:** mine rules on the first 80% of
#    dates and verify out-of-sample behaviour in the final 20% of dates, requiring **at least 2 test co-occurrences**
#    (`test_count >= 2` and `Lift > 1.2`) before calling a rule *Confirmed* (separating 1-visit *Directional* hits),
#    supplemented by a 3-fold expanding-window check across the full 2021–2025 timeline.
# 2. **Incremental revenue simulation (with 95% bootstrap CIs):** projected quarterly gross revenue gain from
#    non-contradicted active Service → Retail pairings across **Conservative (+5 pp)**, **Moderate (+10 pp)**,
#    and **Target (+15 pp)** conversion of currently non-buying eligible visits.

# %%
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, false_discovery_control
from mlxtend.frequent_patterns import fpgrowth, association_rules

import salon_utils as su
import plot_style as ps
ps.apply()
pd.set_option("display.width", 180); pd.set_option("display.max_colwidth", 60)

lines = pd.read_pickle(su.OUT / "clean_lines.pkl")
sessions = pd.read_pickle(su.OUT / "sessions.pkl")
basket_all = pd.read_pickle(su.OUT / "basket_matrix.pkl")
p2 = json.loads((su.OUT / "phase2_summary.json").read_text())
MIN_SUPPORT, MIN_COUNT, MIN_CLIENTS, MIN_LIFT = p2["min_support"], p2["min_count"], p2["min_clients"], 1.2
MIN_TEST_CONFIRM = 2  # minimum out-of-sample co-occurrences required to confirm (1 sale alone is anecdotal)

svc = sessions[sessions["HasService"]].set_index("SessionID")
basket = basket_all.loc[svc.index]
basket = basket.loc[:, basket.any(axis=0)]

# %% [markdown]
# ## 1. Chronological 80 / 20 split
# The split is on **calendar dates**, not random rows: the first 80% of distinct visit dates are Train and
# the final 20% are Test. This mimics real deployment (learn from the past, apply to the future) and
# exposes rules that were only a one-off campaign or season.
#
# **Stricter confirmation standard:** a single purchase in the test window (`test_count = 1`) can keep
# `Lift > 1.2` by chance on a rare product. We therefore require **`test_count >= 2` and `Lift > 1.2`** for
# **`Confirmed (n>=2, lift>1.2)`**, and label single-visit repeats **`Directional (n=1, lift>1.2)`**.

# %%
dates = np.sort(svc["VisitDate"].unique())
cutoff = dates[int(len(dates) * 0.8)]
is_train = (svc["VisitDate"] < cutoff).values
train, test = basket[is_train], basket[~is_train]
print(f"Cut-off date: {pd.Timestamp(cutoff):%d %b %Y}")
print(f"Train: {len(train):,} service visits ({svc['VisitDate'][is_train].min():%b %Y} to {svc['VisitDate'][is_train].max():%b %Y})")
print(f"Test : {len(test):,} service visits ({svc['VisitDate'][~is_train].min():%b %Y} to {svc['VisitDate'][~is_train].max():%b %Y})")

# %%
def mine(bmat, cust):
    fi = fpgrowth(bmat.loc[:, bmat.any(axis=0)], min_support=MIN_SUPPORT, use_colnames=True)
    r = association_rules(fi, metric="lift", min_threshold=1.0)
    r = r[r["antecedents"].map(lambda a: all(i.startswith("S: ") for i in a)) & (r["consequents"].map(len) == 1)].copy()
    r["kind"] = np.where(r["consequents"].map(lambda c: next(iter(c)).startswith("R: ")), "Service -> Retail", "Service -> Service")
    r["count"] = (r["support"] * len(bmat)).round().astype(int)
    r["clients"] = r.apply(lambda x: cust[bmat[list(x["antecedents"] | x["consequents"])].all(axis=1).values].nunique(), axis=1)
    r = r[(r["count"] >= MIN_COUNT) & (r["clients"] >= MIN_CLIENTS) & (r["lift"] > MIN_LIFT) & (r["zhangs_metric"] > 0)].copy()
    # Apply Fisher exact + BH FDR within each rule family, matching Phase 2
    n_tot = len(bmat)
    kept = []
    for _, grp in r.groupby("kind"):
        g = grp.copy()
        n_a = (g["antecedent support"] * n_tot).round().astype(int)
        n_c = (g["consequent support"] * n_tot).round().astype(int)
        n_ac = g["count"].astype(int)
        pvals = [fisher_exact([[ac, max(a - ac, 0)], [max(c - ac, 0), max(n_tot - a - c + ac, 0)]], alternative="greater")[1]
                 for ac, a, c in zip(n_ac, n_a, n_c)]
        g["q_value"] = false_discovery_control(np.asarray(pvals, dtype=float), method="bh")
        kept.append(g[g["q_value"] < 0.05])
    return pd.concat(kept, ignore_index=True) if kept else r.iloc[0:0]

cust_train = pd.Series(train.index.str.split("|").str[0])
train_rules = mine(train, cust_train)
print(train_rules["kind"].value_counts())

# %%
def eval_on(bmat, ante, cons):
    a = bmat[list(ante)].all(axis=1) if all(i in bmat for i in ante) else pd.Series(False, index=bmat.index)
    c = bmat[list(cons)[0]] if list(cons)[0] in bmat else pd.Series(False, index=bmat.index)
    n_a, n_c, n_ac, n = a.sum(), c.sum(), (a & c).sum(), len(bmat)
    conf = n_ac / n_a if n_a else np.nan
    lift = conf / (n_c / n) if n_a and n_c else np.nan
    return int(n_a), int(n_ac), conf, lift

rows = []
for _, r in train_rules.iterrows():
    n_a, n_ac, conf, lift = eval_on(test, r["antecedents"], r["consequents"])
    if n_a == 0:
        status = "Treatment not offered in test window"
    elif n_ac == 0:
        status = "Not repeated in test"
    elif lift > MIN_LIFT and n_ac >= MIN_TEST_CONFIRM:
        status = "Confirmed (n>=2, lift>1.2)"
    elif lift > MIN_LIFT:
        status = "Directional (n=1, lift>1.2)"
    else:
        status = "Weakened (lift <= 1.2)"
    rows.append({"kind": r["kind"],
                 "If client had": " + ".join(sorted(su.strip_prefix(i) for i in r["antecedents"])),
                 "Recommend": su.strip_prefix(next(iter(r["consequents"]))),
                 "train_count": int(r["count"]), "train_conf": r["confidence"], "train_lift": r["lift"],
                 "test_antecedent_visits": n_a, "test_count": n_ac, "test_conf": conf, "test_lift": lift, "status": status})
val = pd.DataFrame(rows).sort_values(["kind", "train_lift"], ascending=[True, False])
summary = pd.crosstab(val["kind"], val["status"], margins=True)
summary

# %%
def retention(df):
    testable = df[df["status"] != "Treatment not offered in test window"]
    confirmed = int((testable["status"] == "Confirmed (n>=2, lift>1.2)").sum())
    directional = int((testable["status"] == "Directional (n=1, lift>1.2)").sum())
    return pd.Series({
        "train rules": len(df),
        "testable rules": len(testable),
        "confirmed (n>=2)": confirmed,
        "directional (n=1)": directional,
        "confirmed rate": confirmed / len(testable) if len(testable) else np.nan,
        "positive direction rate (n>=1)": (confirmed + directional) / len(testable) if len(testable) else np.nan,
    })
ret_tbl = val.groupby("kind").apply(retention, include_groups=False)
ret_tbl

# %% [markdown]
# ### Top Train rules and their Test-window behaviour

# %%
fmt = {"train_conf": "{:.1%}", "train_lift": "{:.1f}", "test_conf": "{:.1%}", "test_lift": "{:.1f}"}
val[val["kind"] == "Service -> Retail"].head(20).style.format(fmt, na_rep="–")

# %%
val[val["kind"] == "Service -> Service"].sort_values("train_count", ascending=False).head(12).style.format(fmt, na_rep="–")

# %% [markdown]
# ### Expanding-window temporal validation (3 chronological test blocks)
# Because salon footfall declined in 2025, the final 20% of dates contains only 329 visits (~11% of history).
# To test temporal persistence across larger unseen samples, we also split the ordered service visits into
# 4 equal chronological quartiles ($Q_1 \dots Q_4$) and evaluate each Phase 2 Service → Retail rule across
# the three out-of-sample blocks $Q_2, Q_3, Q_4$ (counting blocks where the treatment had $\ge 5$ visits).

# %%
full_s2r = pd.read_csv(su.OUT / "rules_service_retail.csv")
blocks = np.array_split(np.arange(len(basket)), 4)
exp_rows = []
for _, r in full_s2r.iterrows():
    antes = ["S: " + x for x in r["If client had"].split(" + ")]
    cons = "R: " + r["Recommend"]
    folds_tested, folds_held, oos_visits, oos_hits = 0, 0, 0, 0
    for f in range(1, 4):
        te_b = basket.iloc[blocks[f]]
        n_a, n_ac, _, lft = eval_on(te_b, antes, [cons])
        oos_visits += n_a
        oos_hits += n_ac
        if n_a >= 5:
            folds_tested += 1
            if n_ac >= 1 and pd.notna(lft) and lft > MIN_LIFT:
                folds_held += 1
    exp_rows.append({
        "If client had": r["If client had"],
        "Recommend": r["Recommend"],
        "full_count": int(r["count"]),
        "active_product": bool(r["active_product"]),
        "oos_visits": oos_visits,
        "oos_hits": oos_hits,
        "folds_held": folds_held,
        "folds_tested": folds_tested,
        "expanding_consistency": f"{folds_held}/{folds_tested}",
    })
exp_val = pd.DataFrame(exp_rows)
exp_val

# %% [markdown]
# ### Category-level validation (treatment category → retail product line)
# Product-level rules rely on 4–15 visits, so a single 329-visit test window cannot confirm many of them
# with `test_count >= 2`. The category layer has far more support; here we also require **`test_count >= 2`
# and `test_lift > 1.2`** before marking a category pairing validated.

# %%
L = lines[lines["LineClass"].isin(su.BASKET_CLASSES)].copy()
L["SessionID"] = su.session_id(L)
L = L[L["SessionID"].isin(svc.index)]
L["CatItem"] = np.where(L["LineClass"] == "paid_retail", "R: " + L["CatCategory"].fillna("Other Skin Care"), "S: " + L["ServiceCategory"].astype(str))
cat_tx = L.groupby("SessionID")["CatItem"].agg(lambda x: sorted(set(x))).reindex(svc.index)
from mlxtend.preprocessing import TransactionEncoder
te = TransactionEncoder(); cb = pd.DataFrame(te.fit(cat_tx).transform(cat_tx), columns=te.columns_, index=cat_tx.index)
cb_tr, cb_te = cb[is_train], cb[~is_train]
crow = []
for s_cat in [c for c in cb.columns if c.startswith("S: ")]:
    for r_cat in [c for c in cb.columns if c.startswith("R: ")]:
        _, tr_n, tr_conf, tr_lift = eval_on(cb_tr, [s_cat], [r_cat])
        if tr_n >= MIN_COUNT and tr_lift > MIN_LIFT:
            n_a, te_n, te_conf, te_lift = eval_on(cb_te, [s_cat], [r_cat])
            crow.append({"Treatment category": s_cat[3:], "Product line": r_cat[3:], "train_count": tr_n, "train_lift": tr_lift,
                         "test_count": te_n, "test_lift": te_lift,
                         "validated": bool(te_n >= MIN_TEST_CONFIRM and te_lift > MIN_LIFT)})
cat_val = pd.DataFrame(crow).sort_values("train_lift", ascending=False)
print(f"Category rules confirmed in test (n>={MIN_TEST_CONFIRM}, lift>1.2): {cat_val['validated'].sum()} of {len(cat_val)} ({cat_val['validated'].mean():.0%})")
cat_val.style.format({"train_lift": "{:.2f}", "test_lift": "{:.2f}"}, na_rep="–")

# %%
plot_df = val[val["test_count"] > 0].copy()
fig, ax = plt.subplots(figsize=(6.8, 4.1))
for i, (k, d) in enumerate(plot_df.groupby("kind")):
    ax.scatter(d["train_lift"], d["test_lift"], s=25 + 15 * np.minimum(d["test_count"], 5),
               color=[ps.RETAIL_C, ps.SERVICE_C][i], label=f"{k} (size = test count)", edgecolor="white", linewidth=0.8)
cat_p = cat_val[cat_val["test_count"] > 0]
ax.scatter(cat_p["train_lift"], cat_p["test_lift"], s=32, marker="s", color=ps.SERIES[2], label="Category -> Product line", edgecolor="white", linewidth=0.8)
ax.axhline(MIN_LIFT, color=ps.TEXT2, ls="--", lw=1); ax.text(1.45, MIN_LIFT * 1.04, "Lift 1.2 threshold", color=ps.TEXT2, va="bottom", fontsize=8)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Lift in Train (first 80% of dates)"); ax.set_ylabel("Lift in Test (final 20%)")
ax.set_title("Out-of-sample Lift in the unseen 20% Test window"); ax.legend(fontsize=8)
fig.tight_layout(); ps.save(fig, su.FIG / "03_temporal_validation.png"); plt.show()

# %% [markdown]
# **Honest reading of the validation results.**
# * At **product level**, cross-sell events are genuinely sparse: in the 329-visit 80/20 test window,
#   only **1 Service → Retail rule (`Picojoie Laser → Doctor Oxygen Repair Concentrate`, `test_count = 3`,
#   test Lift 5.0x)** meets the strict multi-visit confirmation bar (`n >= 2`), while **2 more**
#   (`Eye Treatment → Anti-Fatigue Eye Contour Gel` and `Picojoie Laser → Smooth Balancing Tonic`) show
#   positive directional Lift (`n = 1` in 11–22 visits) and recur across **2/3 to 3/3 expanding windows**.
#   By contrast, pairings that had 22–32 test opportunities with **zero** purchases (`Oxy-Pico → Smart Tone SPF`
#   and `Picojoie → Super Oxygen Mask`) or weakened below Lift 1.2 (`Classic Wellness Facial → Super Oxygen Mask`)
#   did **not** hold up and are excluded from focus projections below.
# * At **category level**, where sample sizes are much larger, **Machine & Luxe Therapies → product line**
#   pairings are genuinely stable (**5 of 9** confirmed with `n >= 2`, led by *Sun Protection Care*,
#   *Toners*, *Swissceuticals* and *Beaubelle Iconnovations*), whereas most *Classic Facials* pairings fade.
#   The Checkout Assistant therefore restricts both product rules and category fallbacks using these validation checks.
#
# ---
# ## 2. Incremental revenue simulation (with bootstrap confidence intervals)
# **Selecting the focus pairings.** From the active, statistically significant (`q < 0.05`) single-treatment
# Service → Retail rules whose treatment is **still sold in the last 4 complete quarters**, we **exclude**
# any rule that failed in the 80/20 test window (*Weakened* or *Not repeated in test* despite being tested),
# require positive expanding-window persistence (`folds_held >= 2` or 80/20 `Confirmed`), and keep
# **one product per treatment** (top 4 distinct treatments) so no visit is ever double-counted.

# %%
prices = pd.read_csv(su.OUT / "product_prices.csv").set_index("ProductName")
failed_80_20 = set(
    val.loc[val["status"].isin(["Weakened (lift <= 1.2)", "Not repeated in test"]), ["If client had", "Recommend"]]
       .itertuples(index=False, name=None)
)
cand = full_s2r[(~full_s2r["If client had"].str.contains(r" \+ ")) & full_s2r["active_product"]].copy()
cand = cand[[(a, b) not in failed_80_20 for a, b in zip(cand["If client had"], cand["Recommend"])]]
cand = cand.merge(val[["If client had", "Recommend", "status", "test_count", "test_lift"]],
                  on=["If client had", "Recommend"], how="left").fillna({"status": "Mined on full history"})
cand = cand.merge(exp_val[["If client had", "Recommend", "folds_held", "folds_tested", "expanding_consistency"]],
                  on=["If client had", "Recommend"], how="left")
# Only treatments still sold in the last 4 complete quarters, with consistent out-of-sample persistence (folds_held >= 2)
_q_end = svc["VisitDate"].max().to_period("Q") - 1
_recent = sessions.loc[sessions["HasService"] & sessions["VisitDate"].dt.to_period("Q").between(_q_end - 3, _q_end), "Items"]
still_sold = {su.strip_prefix(i) for items in _recent for i in items if i.startswith("S: ")}
cand = cand[cand["If client had"].isin(still_sold) & (cand["folds_held"] >= 2)].copy()
cand["priority"] = np.select(
    [cand["status"] == "Confirmed (n>=2, lift>1.2)", cand["status"] == "Directional (n=1, lift>1.2)"],
    [2, 1], default=0
)
cand = cand.sort_values(["priority", "count", "score"], ascending=False).drop_duplicates("If client had").head(4)
cand[["If client had", "Recommend", "count", "clients", "confidence", "wilson_conf", "lift", "status", "expanding_consistency"]]

# %% [markdown]
# **Clarifying conversion uplift (percentage points vs. relative jump)**
# * Baseline conversion for a single product rule is `1.8%–4.0%` of visits. Converting **10%–15% of currently
#   non-buying visits** adds **+10 to +15 percentage points** (`3x–8x` baseline) — that is an **ambitious
#   upper-bound target** (from the project brief's 10%–15% benchmark), **not** a conservative floor.
# * We therefore model **three clearly labelled incremental conversion rates on non-buying eligible visits**:
#   * **Conservative (+5 pp / 5% of non-buyers):** realistic initial adoption (~1 in 20 non-buyers accepts the prompt).
#   * **Moderate (+10 pp / 10% of non-buyers):** brief benchmark lower bound (consistent mandatory front-desk prompts).
#   * **Target (+15 pp / 15% of non-buyers):** brief benchmark upper bound (mandatory prompts + counter bundle pricing).
# * **Gross revenue, not net margin ROI:** most items carry `Cost (MYR) = 0` in the POS lookup tables, so
#   figures represent **incremental gross retail revenue** before product COGS.
# * **95% Bootstrap Confidence Intervals (`B = 2,000`):** resamples quarterly eligible visit counts and empirical
#   net paid unit prices / retail basket values to quantify volume and price uncertainty.

# %%
q_end = svc["VisitDate"].max().to_period("Q") - 1
last4 = pd.period_range(q_end - 3, q_end, freq="Q")
svc_lines = lines[lines["LineClass"].isin(su.SERVICE_CLASSES)].copy()
svc_lines["Q"] = svc_lines["VisitDate"].dt.to_period("Q")
svc_lines["SessionID"] = su.session_id(svc_lines)
all_quarters = pd.period_range(svc_lines["Q"].min(), q_end, freq="Q")
active_quarters = sorted(svc_lines["Q"].unique())
n_quarters = len(active_quarters)

paid_ret_lines = lines[lines["LineClass"] == "paid_retail"].assign(u=lambda d: d["Total"] / d["Qty"])
unit_paid = paid_ret_lines.groupby("ProductName")["u"].median()

roi = []
for _, r in cand.iterrows():
    v_all = svc_lines[svc_lines["ServiceGroup"] == r["If client had"]]
    hist_q = v_all["SessionID"].nunique() / n_quarters
    recent_q = v_all[v_all["Q"].isin(last4)]["SessionID"].nunique() / 4
    price = float(unit_paid.get(r["Recommend"], prices["price"].get(r["Recommend"], np.nan)))
    row = {"Treatment": r["If client had"], "Recommended product": r["Recommend"], "Lift": r["lift"],
           "Baseline conversion": r["confidence"], "Unit price (MYR)": price,
           "Validation": f"{r['status']} ({r['expanding_consistency']} folds)",
           "Eligible visits / qtr (recent)": recent_q, "Eligible visits / qtr (hist. avg)": hist_q}
    for label, elig in [("recent", recent_q), ("hist", hist_q)]:
        non_buyers = elig * (1 - r["confidence"])
        row[f"Gain @5% {label}"] = non_buyers * 0.05 * price
        row[f"Gain @10% {label}"] = non_buyers * 0.10 * price
        row[f"Gain @15% {label}"] = non_buyers * 0.15 * price
    roi.append(row)
roi = pd.DataFrame(roi)
num = [c for c in roi.columns if c.startswith("Eligible") or c.startswith("Gain")]
tot = roi[num].sum()
roi_disp = pd.concat([roi, pd.DataFrame([{"Treatment": "TOTAL", **tot.to_dict()}])], ignore_index=True)
roi_disp.style.format({**{c: "{:,.0f}" for c in num if c.startswith("Gain")}, **{c: "{:.1f}" for c in num if c.startswith("Eligible")},
                       "Lift": "{:.1f}", "Baseline conversion": "{:.1%}", "Unit price (MYR)": "{:,.0f}"}, na_rep="")

# %%
# Bootstrap 95% CI on quarterly gains (resampling quarterly visit counts and empirical paid prices)
rng = np.random.default_rng(42)
B = 2000

def bootstrap_focus(quarters_pool, uplift_rate):
    q_list = list(quarters_pool)
    totals = np.zeros(B)
    for _, r in cand.iterrows():
        v_sub = svc_lines[svc_lines["ServiceGroup"] == r["If client had"]]
        q_counts = np.array([v_sub[v_sub["Q"] == q]["SessionID"].nunique() for q in q_list], dtype=float)
        p_samples = paid_ret_lines.loc[paid_ret_lines["ProductName"] == r["Recommend"], "u"].values
        if len(p_samples) == 0:
            p_samples = np.array([float(prices["price"].get(r["Recommend"], 0.0))])
        sim_q = rng.choice(q_counts, size=(B, len(q_counts)), replace=True).mean(axis=1)
        sim_p = np.median(rng.choice(p_samples, size=(B, min(len(p_samples), 20)), replace=True), axis=1)
        totals += sim_q * (1.0 - r["confidence"]) * uplift_rate * sim_p
    return [round(float(np.percentile(totals, 2.5)), 1), round(float(np.percentile(totals, 97.5)), 1)]

focus_ci = {
    "recent_5": bootstrap_focus(last4, 0.05),
    "recent_10": bootstrap_focus(last4, 0.10),
    "recent_15": bootstrap_focus(last4, 0.15),
    "hist_5": bootstrap_focus(active_quarters, 0.05),
    "hist_10": bootstrap_focus(active_quarters, 0.10),
    "hist_15": bootstrap_focus(active_quarters, 0.15),
}

# Context: current quarterly retail revenue, and broader scenario across ALL Classic-Facial and Machine visits
ret_q = lines[(lines["LineClass"] == "paid_retail")].assign(Q=lambda d: d["VisitDate"].dt.to_period("Q"))
ret_q_recent = ret_q[ret_q["Q"].isin(last4)]["Total"].sum() / 4
ret_q_hist = ret_q["Total"].sum() / ret_q["Q"].nunique()
print(f"Current retail revenue run-rate: MYR {ret_q_recent:,.0f} per quarter (historical avg: MYR {ret_q_hist:,.0f})")
print(f"Top-{len(roi)} focus pairings, recent volume : +5pp MYR {tot['Gain @5% recent']:,.0f} (95% CI {focus_ci['recent_5'][0]:,.0f}–{focus_ci['recent_5'][1]:,.0f}) | "
      f"+10–15pp MYR {tot['Gain @10% recent']:,.0f}–{tot['Gain @15% recent']:,.0f}")
print(f"Top-{len(roi)} focus pairings, typical volume: +5pp MYR {tot['Gain @5% hist']:,.0f} (95% CI {focus_ci['hist_5'][0]:,.0f}–{focus_ci['hist_5'][1]:,.0f}) | "
      f"+10–15pp MYR {tot['Gain @10% hist']:,.0f}–{tot['Gain @15% hist']:,.0f}")

# Broader scenario: lift attachment rate on ALL Classic-Facial and Machine visits (supported by category fallback)
broad_all = svc_lines[svc_lines["ServiceCategory"].isin(["Classic Facials", "Machine & Luxe Therapies"])]
broad = broad_all[broad_all["Q"].isin(last4)]
elig_b = broad["SessionID"].nunique() / 4
elig_b_hist = broad_all["SessionID"].nunique() / n_quarters
att_b = sessions.set_index("SessionID").loc[broad["SessionID"].unique(), "HasRetail"].mean()
ret_baskets = sessions.loc[sessions["RetailRevenue"] > 0, "RetailRevenue"].values
avg_basket = float(np.median(ret_baskets))

def bootstrap_broad(quarters_pool, uplift_rate):
    q_list = list(quarters_pool)
    q_counts = np.array([broad_all[broad_all["Q"] == q]["SessionID"].nunique() for q in q_list], dtype=float)
    sim_q = rng.choice(q_counts, size=(B, len(q_counts)), replace=True).mean(axis=1)
    sim_b = np.median(rng.choice(ret_baskets, size=(B, len(ret_baskets)), replace=True), axis=1)
    gains = sim_q * (1.0 - att_b) * uplift_rate * sim_b
    return [round(float(np.percentile(gains, 2.5)), 1), round(float(np.percentile(gains, 97.5)), 1)]

scenarios_spec = [
    ("recent volume, +5pp (conservative)", elig_b, 0.05, last4),
    ("recent volume, +10pp (moderate)", elig_b, 0.10, last4),
    ("recent volume, +15pp (target)", elig_b, 0.15, last4),
    ("typical volume, +5pp (conservative)", elig_b_hist, 0.05, active_quarters),
    ("typical volume, +10pp (moderate)", elig_b_hist, 0.10, active_quarters),
    ("typical volume, +15pp (target)", elig_b_hist, 0.15, active_quarters),
]
broad_rows = []
for sc_name, e_val, u_val, q_pool in scenarios_spec:
    ci = bootstrap_broad(q_pool, u_val)
    extra = e_val * (1.0 - att_b) * u_val
    broad_rows.append({
        "scenario": sc_name,
        "eligible facial + machine visits / qtr": e_val,
        "current attachment": att_b,
        "extra retail baskets / qtr": extra,
        "median retail basket (MYR)": avg_basket,
        "gain MYR / qtr": extra * avg_basket,
        "ci95_low": ci[0],
        "ci95_high": ci[1],
    })
broad_tbl = pd.DataFrame(broad_rows)
broad_tbl.style.format({"eligible facial + machine visits / qtr": "{:.1f}", "current attachment": "{:.1%}",
                        "extra retail baskets / qtr": "{:.1f}", "median retail basket (MYR)": "{:,.0f}",
                        "gain MYR / qtr": "{:,.0f}", "ci95_low": "{:,.0f}", "ci95_high": "{:,.0f}"})

# %%
fig, ax = plt.subplots(figsize=(8.2, 3.4))
lab = [f"{t}\n→ {p[:34]}" for t, p in zip(roi["Treatment"], roi["Recommended product"])]
y = np.arange(len(roi))
ax.barh(y - 0.24, roi["Gain @5% hist"], height=0.23, color=ps.SERIES[2], label="+5 pp (conservative)")
ax.barh(y, roi["Gain @10% hist"], height=0.23, color=ps.SERIES[0], label="+10 pp (moderate)")
ax.barh(y + 0.24, roi["Gain @15% hist"], height=0.23, color=ps.SERIES[1], label="+15 pp (target)")
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=7.5); ax.invert_yaxis()
ax.set_title("Projected extra gross retail revenue per typical quarter (MYR)"); ax.legend(loc="lower right", fontsize=8)
fig.tight_layout(); ps.save(fig, su.FIG / "03_roi.png"); plt.show()

# %%
val.to_csv(su.OUT / "temporal_validation_rules.csv", index=False)
exp_val.to_csv(su.OUT / "expanding_validation_rules.csv", index=False)
cat_val.to_csv(su.OUT / "temporal_validation_categories.csv", index=False)
roi.to_csv(su.OUT / "roi_simulation.csv", index=False)
broad_tbl.to_csv(su.OUT / "roi_broad_scenario.csv", index=False)
p3 = {"cutoff": str(pd.Timestamp(cutoff).date()), "train_visits": int(len(train)), "test_visits": int(len(test)),
      "min_test_confirm": MIN_TEST_CONFIRM,
      "retention": ret_tbl.reset_index().to_dict(orient="records"),
      "category_validated": int(cat_val["validated"].sum()), "category_total": int(len(cat_val)),
      "roi_recent_5": float(tot["Gain @5% recent"]), "roi_recent_10": float(tot["Gain @10% recent"]), "roi_recent_15": float(tot["Gain @15% recent"]),
      "roi_hist_5": float(tot["Gain @5% hist"]), "roi_hist_10": float(tot["Gain @10% hist"]), "roi_hist_15": float(tot["Gain @15% hist"]),
      "focus_ci": focus_ci,
      "retail_run_rate_q": float(ret_q_recent), "retail_hist_q": float(ret_q_hist),
      "broad": broad_tbl.to_dict(orient="records"), "n_quarters": int(n_quarters), "last4_quarters": [str(q) for q in last4]}
(su.OUT / "phase3_summary.json").write_text(json.dumps(p3, indent=2, default=str))
p3

# %% [markdown]
# ## Phase 3 takeaways
# * Under a strict `test_count >= 2` bar, **category-level machine/laser pairings** and **Picojoie Laser →
#   Doctor Oxygen Repair Concentrate** hold up cleanly in the small 2025 test window, while 3-fold expanding
#   validation confirms multi-period persistence for the remaining focus pairings and filters out pairings
#   that stalled (`0` sales in `22–32` test visits).
# * Distinguishing **+5 pp conservative** adoption from the **+10 to +15 pp benchmark target** (with 95%
#   bootstrap confidence intervals) gives management realistic revenue expectations without new stock or staff.
