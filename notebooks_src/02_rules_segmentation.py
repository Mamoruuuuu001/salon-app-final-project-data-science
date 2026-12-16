# %% [markdown]
# # Phase 2: Association Rule Mining & Behavioral Client Segmentation
# **Part A** mines directed Service → Retail and Service → Service rules with FP-Growth.
# **Part B** builds a two-layer segmentation: deterministic RFM value tiers + behavioral KMeans personas.
#
# Input: the clean tables saved by Phase 1 (`outputs/`).

# %%
import sys, json, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, false_discovery_control
from mlxtend.frequent_patterns import fpgrowth, apriori, association_rules
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA

import salon_utils as su
import plot_style as ps
ps.apply()
pd.set_option("display.width", 180); pd.set_option("display.max_colwidth", 70)

lines = pd.read_pickle(su.OUT / "clean_lines.pkl")
sessions = pd.read_pickle(su.OUT / "sessions.pkl")
basket_all = pd.read_pickle(su.OUT / "basket_matrix.pkl")
# Rule-mining universe = SERVICE VISITS only. The cross-sell decision happens at checkout after a
# treatment, so Lift must compare "buy rate after treatment X" with "buy rate after any treatment".
# Retail-only visits (clients popping in just to buy products) would otherwise inflate P(product) and
# make every service look like it *lowers* retail buying.
svc_ids = set(sessions.loc[sessions["HasService"], "SessionID"])
basket = basket_all[basket_all.index.isin(svc_ids)]
basket = basket.loc[:, basket.any(axis=0)]
N = len(basket)
print(f"{len(basket_all):,} visits in total -> {N:,} service-visit baskets x {basket.shape[1]} items used for mining")

# %% [markdown]
# ---
# # Part A: Directed Association Rule Mining
# ## A1. Why FP-Growth instead of Apriori?
# * **Apriori** generates candidate itemsets level by level and rescans the whole basket matrix for each
#   level. On sparse retail data with many low-frequency items, the candidate list explodes as
#   `min_support` falls, and we *need* a low `min_support` here (see A2).
# * **FP-Growth** compresses all baskets into one prefix tree (FP-tree) in two passes and mines
#   frequent patterns from the tree **without generating candidates**. It returns the same itemsets, faster
#   and with less memory, especially at low support.
#
# Quick benchmark on our matrix:

# %%
bench = []
for ms in [0.005, 0.002, 0.001]:
    t0 = time.perf_counter(); f1 = fpgrowth(basket, min_support=ms, use_colnames=True); t1 = time.perf_counter()
    f2 = apriori(basket, min_support=ms, use_colnames=True, low_memory=True); t2 = time.perf_counter()
    bench.append({"min_support": ms, "itemsets": len(f1), "same result": len(f1) == len(f2),
                  "FP-Growth sec": round(t1 - t0, 3), "Apriori sec": round(t2 - t1, 3)})
pd.DataFrame(bench)

# %% [markdown]
# ## A2. Choosing `min_support`
# Only about 8% of service visits include retail, and those cross-sells spread over ~90 products and ~30 treatment
# groups. Even the most frequent Service → Product pair appears in only about 15 visits (about **0.5% support**).
# A "textbook" threshold such as 1% or 5% returns **zero** Service → Retail rules (see the sweep below).
#
# We therefore sweep thresholds and pick the lowest one that is still statistically defensible.

# %%
def is_svc(s): return all(i.startswith("S: ") for i in s)
def is_ret(s): return all(i.startswith("R: ") for i in s)

def mine(bmat, ms, min_lift=1.0, cust_of=None):
    fi = fpgrowth(bmat, min_support=ms, use_colnames=True)
    if fi.empty:
        return fi, pd.DataFrame()
    r = association_rules(fi, metric="lift", min_threshold=min_lift)
    r["count"] = (r["support"] * len(bmat)).round().astype(int)
    if cust_of is not None:
        # number of DIFFERENT clients behind the rule (guards against one client's repeated routine)
        def n_clients(row):
            cols = list(row["antecedents"] | row["consequents"])
            return cust_of[bmat[cols].all(axis=1).values].nunique()
        r["clients"] = r.apply(n_clients, axis=1)
    r["direction"] = np.select(
        [r["antecedents"].map(is_svc) & r["consequents"].map(lambda c: len(c) == 1 and is_ret(c)),
         r["antecedents"].map(is_svc) & r["consequents"].map(lambda c: len(c) == 1 and is_svc(c))],
        ["Service -> Retail", "Service -> Service"], "other")
    return fi, r

sweep = []
for ms in [0.0006, 0.0008, 0.001, 0.0015, 0.002, 0.003, 0.005, 0.01, 0.02]:
    fi, r = mine(basket, ms, 1.2)
    d = r["direction"].value_counts() if len(r) else pd.Series(dtype=int)
    sweep.append({"min_support": ms, "min visits": int(np.ceil(ms * N)), "frequent itemsets": len(fi),
                  "rules (lift>1.2)": len(r), "Service -> Retail": int(d.get("Service -> Retail", 0)),
                  "Service -> Service": int(d.get("Service -> Service", 0))})
sweep = pd.DataFrame(sweep); sweep

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.plot(sweep["min_support"] * 100, sweep["Service -> Retail"], marker="o", color=ps.RETAIL_C, lw=2, label="Service -> Retail")
ax.plot(sweep["min_support"] * 100, sweep["Service -> Service"], marker="o", color=ps.SERVICE_C, lw=2, label="Service -> Service")
ax.axvline(0.1, color=ps.TEXT2, ls="--", lw=1); ax.text(0.105, ax.get_ylim()[1] * 0.85, " chosen: 0.10%", color=ps.TEXT2)
ax.set_xscale("log"); ax.set_xlabel("min_support (%) - log scale"); ax.set_ylabel("rules with lift > 1.2")
ax.set_title("Directed rules found at each support threshold"); ax.legend()
fig.tight_layout(); ps.save(fig, su.FIG / "02_support_sweep.png"); plt.show()

# %% [markdown]
# **Decision: `min_support = 0.001`** (about 3 of the ~2,900 service visits, tightened to 4 by the count guard). The justification:
# * The number of Service → Retail rules collapses as support rises: only a handful survive at 0.3–0.5%
#   and none at 1%, so a higher threshold would answer "no rules" to a business that clearly does cross-sell.
# * Below 0.1% rules rest on 2–3 visits, which is anecdote, not pattern.
# * To protect against noise we add **three more guards** instead of a higher support:
#   a minimum of **4 co-occurring visits** coming from **at least 3 different clients** (so one loyal client's
#   personal routine cannot become a "rule"), **Lift > 1.2**, and **Zhang's metric > 0**,
#   and then check stability on unseen months in Phase 3.

# %%
MIN_SUPPORT, MIN_COUNT, MIN_CLIENTS, MIN_LIFT = 0.001, 4, 3, 1.2
cust_of = pd.Series(basket.index.str.split("|").str[0])
fi, rules = mine(basket, MIN_SUPPORT, 1.0, cust_of=cust_of)
print(f"{len(fi)} frequent itemsets, {len(rules)} rules before directional filtering")
rules["direction"].value_counts()

# %% [markdown]
# ## A3. Directed filtering and metric evaluation
# **How we avoid popularity bias.** Picojoie Laser and the Super Oxygen mask are the most frequent
# service and product. Ranking by *support* (or even confidence) would always promote them, simply because they
# are everywhere. Instead:
# * **Lift** = P(Product | Service) / P(Product). Values above 1 mean the treatment *raises* the chance of
#   the purchase above its normal popularity. A popular product needs a genuinely higher rate after the
#   treatment to score well.
# * **Zhang's metric** (−1 to +1) compares P(Product | Service) with P(Product | no Service). Near +1
#   means the product is bought almost only with that treatment. It is robust to the size of either item.
# * **Confidence** is the practical conversion rate the receptionist can expect, but raw Confidence and raw Lift
#   over-reward tiny sample sizes (e.g. a limited-edition item bought only 4 times total gets Lift ≈ 70x).
#
# **How we guard against small-sample & rare-item bias:**
# 1. **Exact significance + multiple-testing control:** every directed rule is tested with a one-sided
#    **Fisher's exact test** and adjusted across all candidate rules via **Benjamini–Hochberg FDR** (`q_value < 0.05`).
# 2. **Wilson 95% lower bound on Confidence (`wilson_conf`)** + **Empirical-Bayes smoothed Lift (`eb_lift`,
#    pseudocount $m = 10$ on baseline product frequency)**: rules are ranked by `score = eb_lift * wilson_conf`
#    so a rule backed by 10–15 visits is not buried behind a 4-visit fluke.
# 3. **Active-catalog flag (`active_product`):** products with zero sales in the last 4 complete quarters
#    (such as discontinued 2023 limited-edition sets) are flagged so the front-desk app never pitches dead stock.
#
# Kept rules require: Lift > 1.2, Zhang > 0, count ≥ 4, distinct clients ≥ 3, and BH-adjusted `q_value < 0.05`.

# %%
def wilson_lower(k, n, z=1.96):
    p = np.asarray(k, dtype=float) / np.maximum(n, 1)
    denom = 1.0 + z**2 / np.maximum(n, 1)
    centre = p + z**2 / (2.0 * np.maximum(n, 1))
    half = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * np.maximum(n, 1))) / np.maximum(n, 1))
    return np.clip((centre - half) / denom, 0.0, 1.0)

# Active retail products & treatments = sold at least once in the last 4 complete quarters
_q_end = sessions.loc[sessions["HasService"], "VisitDate"].max().to_period("Q") - 1
_last4 = pd.period_range(_q_end - 3, _q_end, freq="Q")
_ret_recent = lines[(lines["LineClass"] == "paid_retail") & lines["VisitDate"].dt.to_period("Q").isin(_last4)]
ACTIVE_PRODUCTS = set(_ret_recent["ProductName"].dropna().unique())

def enrich_stats(r, bmat, prior_m=10.0):
    out = r.copy()
    if out.empty:
        return out
    n_tot = len(bmat)
    n_a = (out["antecedent support"] * n_tot).round().astype(int)
    n_c = (out["consequent support"] * n_tot).round().astype(int)
    n_ac = out["count"].astype(int)
    pvals = [
        fisher_exact([[ac, max(a - ac, 0)], [max(c - ac, 0), max(n_tot - a - c + ac, 0)]], alternative="greater")[1]
        for ac, a, c in zip(n_ac, n_a, n_c)
    ]
    out["p_value"] = pvals
    out["q_value"] = false_discovery_control(np.asarray(pvals, dtype=float), method="bh")
    out["wilson_conf"] = wilson_lower(n_ac, n_a)
    out["eb_lift"] = out["confidence"] / ((n_c + prior_m) / (n_tot + prior_m))
    out["If client had"] = out["antecedents"].map(lambda s: " + ".join(sorted(su.strip_prefix(i) for i in s)))
    out["Recommend"] = out["consequents"].map(lambda s: su.strip_prefix(next(iter(s))))
    out["active_product"] = out["Recommend"].isin(ACTIVE_PRODUCTS)
    out["score"] = out["eb_lift"] * out["wilson_conf"]
    return out

directed = rules[
    (rules["direction"].isin(["Service -> Retail", "Service -> Service"]))
    & (rules["count"] >= MIN_COUNT)
    & (rules["clients"] >= MIN_CLIENTS)
    & (rules["lift"] > MIN_LIFT)
    & (rules["zhangs_metric"] > 0)
].copy()
# Apply BH multiple-testing correction within each rule family
parts = []
for d_kind, grp in directed.groupby("direction"):
    parts.append(enrich_stats(grp, basket))
valid_all = pd.concat(parts, ignore_index=True)
fdr_dropped = valid_all[valid_all["q_value"] >= 0.05]
valid = valid_all[valid_all["q_value"] < 0.05].copy()
removed = rules[(rules["count"] >= MIN_COUNT) & (rules["lift"] > MIN_LIFT) & (rules["clients"] < MIN_CLIENTS)]
print(f"{len(removed)} rules dropped by the >= {MIN_CLIENTS} distinct-clients guard; "
      f"{len(fdr_dropped)} borderline rules dropped by Benjamini-Hochberg FDR (q >= 0.05)")
cols = ["If client had", "Recommend", "count", "clients", "support", "confidence", "wilson_conf",
        "lift", "eb_lift", "zhangs_metric", "q_value", "active_product", "score"]
s2r_all = valid[valid["direction"] == "Service -> Retail"].sort_values(["active_product", "score"], ascending=[False, False])
s2r = s2r_all[s2r_all["active_product"]].copy()
discontinued_s2r = s2r_all[~s2r_all["active_product"]]
if len(discontinued_s2r):
    print("Flagged inactive/discontinued product rule(s) excluded from live checkout prompts:",
          list(zip(discontinued_s2r["If client had"], discontinued_s2r["Recommend"])))
s2s = valid[valid["direction"] == "Service -> Service"].sort_values("score", ascending=False)
print(f"Significant Service -> Retail rules (q < 0.05): {len(s2r_all)} ({len(s2r)} active products) | Service -> Service rules: {len(s2s)}")
top_pair = rules[rules["direction"] == "Service -> Retail"].sort_values("count", ascending=False).iloc[0]
print(f"Most frequent Service -> Retail pair: {int(top_pair['count'])} visits = {top_pair['support']:.2%} support")
s2r_all[cols].style.format({"support": "{:.2%}", "confidence": "{:.1%}", "wilson_conf": "{:.1%}",
                            "lift": "{:.2f}", "eb_lift": "{:.2f}", "zhangs_metric": "{:.2f}",
                            "q_value": "{:.4f}", "score": "{:.3f}"})

# %% [markdown]
# ### Popularity-bias check: what would "support-only" ranking have recommended?

# %%
all_s2r = enrich_stats(rules[rules["direction"] == "Service -> Retail"], basket)
disp_cols = ["If client had", "Recommend", "count", "clients", "support", "confidence", "wilson_conf", "lift", "eb_lift", "q_value", "score"]
print("Top 5 Service -> Retail by SUPPORT (popularity):")
display(all_s2r.sort_values("support", ascending=False)[disp_cols].head(5))
print("Top 5 active Service -> Retail by our Smoothed-Lift x Wilson-Confidence score (q < 0.05):")
display(s2r[disp_cols].head(5))

# %% [markdown]
# ### Service → Service upgrade / pairing rules

# %%
s2s[disp_cols].head(15).style.format({"support": "{:.2%}", "confidence": "{:.1%}", "wilson_conf": "{:.1%}",
                                      "lift": "{:.2f}", "eb_lift": "{:.2f}", "q_value": "{:.4f}", "score": "{:.3f}"})

# %% [markdown]
# ## A4. Category-level rules (a more stable back-up layer)
# Because product-level rules are sparse, we also mine **treatment category → retail product line**
# (e.g. *Machine & Luxe Therapies → Swissceuticals*). These have more support and are used by the
# Streamlit app when a selected treatment has no product-level rule of its own.

# %%
b = lines[lines["LineClass"].isin(su.BASKET_CLASSES)].copy()
b["SessionID"] = su.session_id(b)
b["CatItem"] = np.where(b["LineClass"] == "paid_retail", "R: " + b["CatCategory"].fillna("Other Skin Care"),
                        "S: " + b["ServiceCategory"].astype(str))
cat_tx = b[b["SessionID"].isin(svc_ids)].groupby("SessionID")["CatItem"].agg(lambda x: sorted(set(x)))
from mlxtend.preprocessing import TransactionEncoder
te = TransactionEncoder(); cat_basket = pd.DataFrame(te.fit(cat_tx).transform(cat_tx), columns=te.columns_)
cat_basket.index = cat_tx.index
_, cat_rules = mine(cat_basket, 0.002, 1.0, cust_of=pd.Series(cat_tx.index.str.split("|").str[0]))
cat_rules = cat_rules[(cat_rules["direction"] == "Service -> Retail") & (cat_rules["antecedents"].map(len) == 1)]
cat_rules = cat_rules[(cat_rules["lift"] > MIN_LIFT) & (cat_rules["clients"] >= MIN_CLIENTS)]
cat_rules = enrich_stats(cat_rules, cat_basket)
cat_rules = cat_rules[cat_rules["q_value"] < 0.05].sort_values("score", ascending=False)
cat_cols = ["If client had", "Recommend", "count", "clients", "support", "confidence", "wilson_conf", "lift", "zhangs_metric", "q_value", "score"]
cat_rules[cat_cols].head(15).style.format({"support": "{:.2%}", "confidence": "{:.1%}", "wilson_conf": "{:.1%}",
                                           "lift": "{:.2f}", "zhangs_metric": "{:.2f}", "q_value": "{:.4f}", "score": "{:.3f}"})

# %%
# Plain-English versions for the report / app
def plain(r):
    return (f"Visits with {r['If client had']} are {r['lift']:.1f}x more likely than an average treatment visit to include "
            f"{r['Recommend']} ({r['confidence']:.1%} observed, Wilson lower bound {r['wilson_conf']:.1%}, q={r['q_value']:.4f}).")
for _, r in s2r.head(5).iterrows():
    print("•", plain(r))

# %%
keep_cols = ["If client had", "Recommend", "count", "clients", "support", "confidence", "wilson_conf",
             "lift", "eb_lift", "zhangs_metric", "p_value", "q_value", "active_product", "score", "direction"]
s2r_all[keep_cols].to_csv(su.OUT / "rules_service_retail.csv", index=False)
s2s[keep_cols].to_csv(su.OUT / "rules_service_service.csv", index=False)
cat_rules[keep_cols].to_csv(su.OUT / "rules_category_retail.csv", index=False)

# %% [markdown]
# ### Product-level evidence behind each category pattern
# A category pattern says *which product line* to offer, but the app must name a **specific product**.
# Picking simply the best-seller of that line is not enough: that product may never have been bought
# after this kind of treatment. So for every category → product line pattern we keep only the products
# that were **actually bought in visits containing that treatment category**, under the same guards as the
# product rules (≥ 4 visits, ≥ 3 different clients, Lift > 1.2), and we store their own count, Confidence,
# Lift and Zhang's metric.

# %%
sess_cats = basket.index.to_series().map(dict(zip(sessions["SessionID"], sessions["Items"])))
cat_of_visit = sess_cats.map(lambda it: {su.SERVICE_CATEGORY.get(su.strip_prefix(i), "Other Services") for i in it if i.startswith("S: ")})
line_of_prod = lines[lines["LineClass"] == "paid_retail"].groupby("ProductName")["CatCategory"].agg(
    lambda x: x.dropna().mode().iloc[0] if x.notna().any() else "Other Skin Care")
cp_rows = []
for _, cr in cat_rules.iterrows():
    A = cat_of_visit.map(lambda c: cr["If client had"] in c).values
    for prod in line_of_prod[line_of_prod == cr["Recommend"]].index:
        col = "R: " + prod
        if col not in basket:
            continue
        C = basket[col].values
        n_a, n_c, n_ac = A.sum(), C.sum(), (A & C).sum()
        if n_ac == 0:
            continue
        conf, p_c = n_ac / n_a, n_c / N
        conf_not = (C & ~A).sum() / (~A).sum() if (~A).sum() else 0
        zhang = (conf - conf_not) / max(conf, conf_not) if max(conf, conf_not) else 0
        _, pval = fisher_exact([[int(n_ac), int(n_a - n_ac)], [int(n_c - n_ac), int(N - n_a - n_c + n_ac)]], alternative="greater")
        w_low = float(wilson_lower(n_ac, n_a))
        eb_l = conf / ((n_c + 10.0) / (N + 10.0))
        cp_rows.append({"If client had": cr["If client had"], "Product line": cr["Recommend"], "Recommend": prod,
                        "count": int(n_ac), "clients": int(cust_of[A & C].nunique()), "support": n_ac / N,
                        "confidence": conf, "wilson_conf": w_low, "lift": conf / p_c, "eb_lift": eb_l,
                        "zhangs_metric": zhang, "p_value": pval, "active_product": prod in ACTIVE_PRODUCTS})
cat_prod = pd.DataFrame(cp_rows)
cat_prod = cat_prod[(cat_prod["count"] >= MIN_COUNT) & (cat_prod["clients"] >= MIN_CLIENTS)
                    & (cat_prod["lift"] > MIN_LIFT) & cat_prod["active_product"]].copy()
cat_prod["q_value"] = false_discovery_control(cat_prod["p_value"].values, method="bh")
cat_prod["score"] = cat_prod["eb_lift"] * cat_prod["wilson_conf"]
cat_prod = cat_prod.sort_values("score", ascending=False)
cat_prod.to_csv(su.OUT / "rules_category_products.csv", index=False)
print(f"{len(cat_prod)} active products have their own supporting visits inside a category pattern")
cat_prod.style.format({"support": "{:.2%}", "confidence": "{:.1%}", "wilson_conf": "{:.1%}",
                       "lift": "{:.2f}", "eb_lift": "{:.2f}", "zhangs_metric": "{:.2f}",
                       "q_value": "{:.4f}", "score": "{:.3f}"})

# %% [markdown]
# ---
# # Part B: Behavioral & Category-Affinity Segmentation
# ## B1. Why raw RFM + KMeans fails here (evidence)
# Compute Recency, Frequency and Monetary per client, then look at their shape.

# %%
# Segmentation is per client, so anonymous walk-in lines (no valid CS code) are left out here.
# Client Monetary uses full net cash received across ALL POS lines (including Type C membership top-ups,
# generic flexi/promo bundles, and Harmony Facial courses, while negative Type U wallet redemptions and
# SP(R) refunds automatically offset credit usage so package-heavy clients are neither under-counted nor double-counted).
sessions = sessions[su.valid_code(sessions["CustomerCode"])].copy()
snapshot = sessions["VisitDate"].max() + pd.Timedelta(days=1)
net_client_spend = lines[su.valid_code(lines["CustomerCode"])].groupby("CustomerCode")["Total"].sum().clip(lower=0.0)
rfm = sessions.groupby("CustomerCode").agg(
    Recency=("VisitDate", lambda d: (snapshot - d.max()).days),
    Frequency=("SessionID", "size"),
)
rfm["Monetary"] = net_client_spend.reindex(rfm.index).fillna(0.0)
print(rfm.describe().round(1))
print("\nSkewness:\n", rfm.skew().round(2))
print("\nSpearman r(Frequency, Monetary) =", round(rfm["Frequency"].corr(rfm["Monetary"], method="spearman"), 2),
      "| Pearson on log values =", round(np.log1p(rfm["Frequency"]).corr(np.log1p(rfm["Monetary"])), 2),
      "(slightly below 0.8 because prepaid package clients make many MYR 0 redemption visits after one upfront payment)")

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, c in zip(axes, ["Recency", "Frequency", "Monetary"]):
    ax.hist(rfm[c], bins=40, color=ps.SERVICE_C, edgecolor="white", linewidth=0.5)
    ax.set_title(f"{c} (skew {rfm[c].skew():.1f})")
fig.suptitle("Raw RFM is a heavily right-skewed continuous cloud", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); ps.save(fig, su.FIG / "02_rfm_skew.png"); plt.show()

# %%
# Demonstration only: KMeans on RAW RFM (what the brief warns against)
raw_demo = []
for k in range(2, 7):
    km = KMeans(k, n_init=10, random_state=42).fit(rfm)
    sizes = np.bincount(km.labels_)
    raw_demo.append({"k": k, "silhouette": round(silhouette_score(rfm, km.labels_), 3),
                     "cluster sizes": sorted(sizes.tolist(), reverse=True),
                     "largest cluster share": f"{sizes.max() / sizes.sum():.0%}"})
pd.DataFrame(raw_demo)

# %% [markdown]
# The raw-RFM KMeans result shows the three failure modes from the brief:
# 1. **Outlier distortion:** a few high-spending package buyers form tiny clusters while most clients
#    are lumped into one giant cluster. The silhouette looks "high" only because of that imbalance.
# 2. **Collinearity:** Frequency and Monetary move together, so spend is effectively counted twice and
#    the clusters just slice a gradient into Low / Medium / High spend.
# 3. **No product context:** "High Monetary" does not tell a receptionist *what* to recommend.
#
# So we use **two separate layers**.
#
# ## B2. Layer 1: Deterministic RFM value tiers (rule-based)
# Quartile scores with `pd.qcut` (on ranks, because many clients share the same Frequency), 4 = best,
# anchored by a **fixed 180-day (6-month) active recency window**. Pure relative recency quartiles alone
# would label clients gone for nearly a year as "Champions" because overall salon footfall declined after 2022
# (`R = 3` spans 388–718 days). Combining `pd.qcut` quartiles with `Recency <= 180` days ensures Champions
# and New Clients are genuinely active today.

# %%
ACTIVE_DAYS = 180
rfm["R"] = pd.qcut(rfm["Recency"].rank(method="first", ascending=False), 4, labels=[1, 2, 3, 4]).astype(int)
rfm["F"] = pd.qcut(rfm["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
rfm["M"] = pd.qcut(rfm["Monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)

def tier(r):
    # One-visit clients (~57% of clients) are tagged first using the 180-day active window.
    # Repeat clients require R == 4 AND Recency <= 180 days (plus M >= 3) to qualify as Champions;
    # R == 4 repeat clients in the 6-12 month cooling window (or lower-spend active repeats) are Promising Regulars;
    # repeat clients absent > 1 year (R <= 3) split by Monetary quartile into At-Risk Regulars vs Hibernating Occasionals.
    is_active = (r["R"] == 4) and (r["Recency"] <= ACTIVE_DAYS)
    in_top_r_quartile = (r["R"] == 4)
    if r["Frequency"] == 1:
        return "New Clients" if is_active else "One-Time Walk-Ins"
    if is_active and r["M"] >= 3:
        return "Champions"
    if in_top_r_quartile:
        return "Promising Regulars"
    if r["M"] >= 3:
        return "At-Risk Regulars"
    return "Hibernating Occasionals"

rfm["RFM_Tier"] = rfm.apply(tier, axis=1)
tier_order = ["Champions", "Promising Regulars", "At-Risk Regulars", "Hibernating Occasionals",
              "New Clients", "One-Time Walk-Ins"]
tier_tbl = (rfm.groupby("RFM_Tier").agg(clients=("R", "size"), avg_recency_days=("Recency", "mean"),
                                         avg_visits=("Frequency", "mean"), avg_spend=("Monetary", "mean"),
                                         total_spend=("Monetary", "sum"))
               .reindex(tier_order).dropna(how="all"))
tier_tbl["share_of_clients"] = tier_tbl["clients"] / tier_tbl["clients"].sum()
tier_tbl["share_of_revenue"] = tier_tbl["total_spend"] / tier_tbl["total_spend"].sum()
tier_tbl.style.format({"avg_recency_days": "{:.0f}", "avg_visits": "{:.1f}", "avg_spend": "MYR {:,.0f}",
                       "total_spend": "MYR {:,.0f}", "share_of_clients": "{:.0%}", "share_of_revenue": "{:.0%}"})

# %% [markdown]
# ## B3. Layer 2: Behavioral & category-affinity features

# %%
L = lines[lines["LineClass"].isin(su.BASKET_CLASSES) & su.valid_code(lines["CustomerCode"])].copy()
L["SessionID"] = su.session_id(L)
paid = L[L["Total"] > 0]
cust = pd.DataFrame(index=rfm.index)
svc_rev = paid[paid["LineClass"] != "paid_retail"].groupby("CustomerCode")["Total"].sum()
ret_rev = paid[paid["LineClass"] == "paid_retail"].groupby("CustomerCode")["Total"].sum()
cust["Retail_Spend_Ratio"] = (ret_rev / (svc_rev.add(ret_rev, fill_value=0))).reindex(cust.index).fillna(0)

pkg_sess = sessions.assign(pkg=sessions["HasRedemption"] | sessions["HasPackagePurchase"] | sessions["HasFOC"])
cust["Package_FOC_Ratio"] = pkg_sess.groupby("CustomerCode")["pkg"].mean()

disc = paid.groupby("CustomerCode").agg(d=("Discount", "sum"), g=("GrossValue", "sum"))
cust["Discount_Sensitivity"] = (disc["d"] / disc["g"].replace(0, np.nan)).clip(0, 1).reindex(cust.index).fillna(0)

# Category shares: share of a client's TREATMENT LINES in each category. (Prepaid redemptions are
# MYR 0 at the counter, so a pure MYR-spend share would make package clients' preferences invisible.)
svc_l = L[L["LineClass"].isin(su.SERVICE_CLASSES)]
shares = pd.crosstab(svc_l["CustomerCode"], svc_l["ServiceCategory"], normalize="index")
for c in su.SERVICE_CATEGORIES:
    cust["Share_" + c.split(" ")[0].replace("&", "")] = shares.get(c, pd.Series(dtype=float)).reindex(cust.index).fillna(0)
cust = cust.rename(columns={"Share_Classic": "Share_Classic_Facials", "Share_Machine": "Share_Machine_Luxe",
                            "Share_Body": "Share_Body_Massage", "Share_TCM": "Share_TCM_Holistic", "Share_Other": "Share_Other_Services"})
cust["Retail_Only"] = (shares.sum(axis=1).reindex(cust.index).fillna(0) == 0).astype(float)
cust["Avg_Ticket"] = rfm["Monetary"] / rfm["Frequency"]
cust.describe().T.round(3)

# %% [markdown]
# `Avg_Ticket` is right-skewed, so the pipeline applies `np.log1p` to it (→ **Log_Avg_Ticket**). Ratio
# features are already bounded 0–1 and pass through. Everything is then standardised so no
# feature dominates the distance metric. Scaling happens **inside** the pipeline (no leakage when the
# pipeline is refitted on new data).

# %%
FEATURES = ["Retail_Spend_Ratio", "Package_FOC_Ratio", "Discount_Sensitivity", "Share_Classic_Facials",
            "Share_Machine_Luxe", "Share_Body_Massage", "Share_TCM_Holistic", "Retail_Only", "Avg_Ticket"]
X = cust[FEATURES]

def make_pipe(k):
    pre = ColumnTransformer([("log_ticket", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), ["Avg_Ticket"]),
                             ("ratios", "passthrough", FEATURES[:-1])])
    return Pipeline([("features", pre), ("scale", StandardScaler()), ("kmeans", KMeans(n_clusters=k, n_init=25, random_state=42))])

evals = []
for k in range(2, 9):
    p = make_pipe(k).fit(X)
    Z = p[:-1].transform(X)
    evals.append({"k": k, "inertia": p["kmeans"].inertia_, "silhouette": silhouette_score(Z, p["kmeans"].labels_),
                  "smallest cluster": int(np.bincount(p["kmeans"].labels_).min())})
evals = pd.DataFrame(evals); evals.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
axes[0].plot(evals["k"], evals["inertia"], marker="o", color=ps.SERVICE_C, lw=2); axes[0].set_title("Elbow method (inertia)")
axes[1].plot(evals["k"], evals["silhouette"], marker="o", color=ps.RETAIL_C, lw=2); axes[1].set_title("Silhouette score")
for ax in axes: ax.set_xlabel("k")
fig.tight_layout(); ps.save(fig, su.FIG / "02_elbow_silhouette.png"); plt.show()

# %% [markdown]
# **Choosing k.** We look for the elbow in inertia, a good silhouette, and clusters a receptionist can act
# on (no tiny clusters). The value below is picked by the best silhouette among k = 4–6, the range where
# every cluster still maps to a distinct cross-sell strategy.

# %%
cand = evals[evals["k"].between(4, 6)]
K = int(cand.loc[cand["silhouette"].idxmax(), "k"])
pipe = make_pipe(K).fit(X)
cust["Cluster"] = pipe["kmeans"].labels_
print("Chosen k =", K, "| silhouette =", round(evals.set_index("k").loc[K, "silhouette"], 3))
prof = cust.groupby("Cluster")[FEATURES].mean()
prof["clients"] = cust["Cluster"].value_counts()
prof.round(2)

# %% [markdown]
# ### Naming the clusters
# Each cluster is named by its most distinctive feature (largest standardised centroid value).

# %%
z = (prof[FEATURES] - X.mean()) / X.std()
NAMES = {
    "Retail_Only": "Retail-Only Product Shoppers",
    "Retail_Spend_Ratio": "Full-Price Skincare Enthusiasts",
    "Package_FOC_Ratio": "Prepaid Package Regulars",
    "Share_Body_Massage": "Body Slimming Package Regulars",
    "Share_Machine_Luxe": "Machine & Laser Devotees",
    "Share_Classic_Facials": "Classic Facial Loyalists",
    "Share_TCM_Holistic": "TCM Wellness Seekers",
    "Discount_Sensitivity": "Promo-Driven Bargain Seekers",
    "Avg_Ticket": "High-Ticket Treatment Buyers",
}
used, persona = set(), {}
for c in z.max(axis=1).sort_values(ascending=False).index:
    for f in z.loc[c].sort_values(ascending=False).index:
        if NAMES[f] not in used:
            persona[c] = NAMES[f]; used.add(NAMES[f]); break
cust["Persona"] = cust["Cluster"].map(persona)
z.assign(Persona=pd.Series(persona)).set_index("Persona").round(2)

# %%
fig, ax = plt.subplots(figsize=(9, 3.6))
zz = z.copy(); zz.index = [persona[i] for i in zz.index]
im = ax.imshow(zz.values, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels([f.replace("_", " ") for f in FEATURES], rotation=35, ha="right", fontsize=8)
ax.set_yticks(range(len(zz))); ax.set_yticklabels(zz.index, fontsize=9); ax.grid(False)
for i in range(zz.shape[0]):
    for j in range(zz.shape[1]):
        v = zz.values[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 1.6 else "#191919")
fig.colorbar(im, ax=ax, fraction=0.025, label="z-score vs all clients")
ax.set_title("Persona profiles (standardised feature means)")
fig.tight_layout(); ps.save(fig, su.FIG / "02_persona_heatmap.png"); plt.show()

# %% [markdown]
# ## B4. Critique: discrete groups or archetypes on a continuum?

# %%
Z = pipe[:-1].transform(X)
pcs = PCA(2, random_state=42).fit(Z); P = pcs.transform(Z)
fig, ax = plt.subplots(figsize=(7, 4.4))
for i, c in enumerate(sorted(cust["Cluster"].unique())):
    m = cust["Cluster"].values == c
    ax.scatter(P[m, 0], P[m, 1], s=12, alpha=0.6, color=ps.SERIES[i % 8], label=persona[c], edgecolor="white", linewidth=0.3)
ax.set_xlabel(f"PC1 ({pcs.explained_variance_ratio_[0]:.0%} var)"); ax.set_ylabel(f"PC2 ({pcs.explained_variance_ratio_[1]:.0%} var)")
ax.set_title("Clients in PCA space, coloured by persona"); ax.legend(fontsize=7, loc="best")
fig.tight_layout(); ps.save(fig, su.FIG / "02_pca_personas.png"); plt.show()

from sklearn.metrics import silhouette_samples
sil = silhouette_samples(Z, cust["Cluster"])
cust["silhouette"] = sil
display(cust.groupby("Persona")["silhouette"].agg(["mean", lambda s: (s < 0.1).mean()]).rename(columns={"<lambda_0>": "share weakly assigned (<0.1)"}).round(2))

# Cluster stability check: Adjusted Rand Index across 20 random seeds and 100 bootstrap resamples
base_labels = cust["Cluster"].values
seed_ari = float(np.mean([adjusted_rand_score(base_labels, KMeans(K, n_init=25, random_state=s).fit_predict(Z)) for s in range(20)]))
rng = np.random.default_rng(42)
boot_aris = []
for _ in range(100):
    idx = rng.integers(0, len(Z), size=len(Z))
    km_b = KMeans(K, n_init=10, random_state=int(rng.integers(10000))).fit(Z[idx])
    boot_aris.append(adjusted_rand_score(base_labels, km_b.predict(Z)))
boot_ari = float(np.mean(boot_aris))
print(f"Partition stability (Adjusted Rand Index): across 20 seeds = {seed_ari:.3f} | across 100 bootstrap resamples = {boot_ari:.3f}")

# %% [markdown]
# **Interpretation.** The silhouette score is moderate, not high. A few personas (for example the
# retail-only shoppers and body-slimming course clients) are fairly well separated because they are
# defined by an almost binary behaviour. The facial, machine and TCM groups overlap in PCA space and have
# many weakly-assigned members: clients drift between treatments over time.
# The honest reading is that these clusters are **behavioural archetypes along a continuum**, not hard
# boxes. That is still what the business needs: each archetype maps to a different checkout pitch, and
# the app treats persona as a *tailoring hint*, not a hard filter.
#
# ## B5. Combine the two layers

# %%
seg = rfm.join(cust[["Persona", "Cluster"] + FEATURES])
xt = pd.crosstab(seg["Persona"], seg["RFM_Tier"])[[t for t in tier_order if t in seg["RFM_Tier"].unique()]]
xt

# %%
persona_tbl = seg.groupby("Persona").agg(
    clients=("R", "size"), avg_visits=("Frequency", "mean"), avg_spend=("Monetary", "mean"),
    retail_ratio=("Retail_Spend_Ratio", "mean"), package_ratio=("Package_FOC_Ratio", "mean"),
    discount=("Discount_Sensitivity", "mean"),
    top_rfm_tier=("RFM_Tier", lambda s: s.value_counts().index[0]),
    champions_share=("RFM_Tier", lambda s: (s == "Champions").mean()),
    at_risk_share=("RFM_Tier", lambda s: (s == "At-Risk Regulars").mean()),
).sort_values("clients", ascending=False)
persona_tbl.style.format({"avg_visits": "{:.1f}", "avg_spend": "MYR {:,.0f}", "retail_ratio": "{:.0%}",
                          "package_ratio": "{:.0%}", "discount": "{:.0%}", "champions_share": "{:.0%}", "at_risk_share": "{:.0%}"})

# %% [markdown]
# ### Product affinity by persona (feeds persona-aware ranking in the app)

# %%
ret_l = lines[lines["LineClass"] == "paid_retail"].merge(seg[["Persona"]], left_on="CustomerCode", right_index=True)
aff = (ret_l.groupby(["Persona", "ProductName"])["Qty"].sum()
            .groupby(level=0).transform(lambda s: s / s.sum()).rename("persona_share").reset_index())
aff.sort_values(["Persona", "persona_share"], ascending=[True, False]).groupby("Persona").head(3)

# %%
seg.reset_index().to_csv(su.OUT / "client_segments.csv", index=False)
persona_tbl.to_csv(su.OUT / "persona_profiles.csv")
tier_tbl.to_csv(su.OUT / "rfm_tiers.csv")
aff.to_csv(su.OUT / "persona_product_affinity.csv", index=False)
import joblib; joblib.dump(pipe, su.OUT / "persona_pipeline.joblib")

# Product price list for the app (catalogue list price, else median paid unit price)
rp = lines[lines["LineClass"] == "paid_retail"].assign(unit=lambda d: d["Total"] / d["Qty"])
prices = rp.groupby("ProductName").agg(list_price=("ListPrice", "median"), median_paid=("unit", "median"),
                                       category=("CatCategory", lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "Other Skin Care"),
                                       units_sold=("Qty", "sum"))
prices["price"] = prices["list_price"].where(prices["list_price"] > 0, prices["median_paid"]).round(0)
prices.reset_index().to_csv(su.OUT / "product_prices.csv", index=False)

p2 = {"min_support": MIN_SUPPORT, "min_count": MIN_COUNT, "min_clients": MIN_CLIENTS,
      "n_s2r": int(len(s2r_all)), "n_s2r_active": int(len(s2r)), "n_s2s": int(len(s2s)), "k": K,
      "silhouette": float(evals.set_index("k").loc[K, "silhouette"]),
      "ari_seeds": round(seed_ari, 3), "ari_bootstrap": round(boot_ari, 3),
      "active_recency_days": ACTIVE_DAYS, "personas": persona,
      "spearman_FM": float(rfm["Frequency"].corr(rfm["Monetary"], method="spearman")),
      "log_pearson_FM": float(np.log1p(rfm["Frequency"]).corr(np.log1p(rfm["Monetary"])))}
(su.OUT / "phase2_summary.json").write_text(json.dumps({k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in p2.items()}, indent=2))
p2

# %% [markdown]
# ## Phase 2 takeaways
# * Cross-sell signals exist but are **niche**: they are concentrated in facial and laser treatments,
#   which is why a low, well-guarded support threshold was needed.
# * Lift and Zhang's metric surface specific treatment → product pairings that a popularity ranking
#   would bury under Picojoie and the best-selling mask.
# * RFM tiers answer *how valuable / how at-risk* a client is; behavioral personas answer *what to pitch*.
