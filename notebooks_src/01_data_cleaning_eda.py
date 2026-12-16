# %% [markdown]
# # Phase 1: Data Cleaning, Normalization & Domain EDA
# **Project:** Beauty Salon Service-to-Retail Cross-Sell & Client Segmentation
#
# This notebook turns the raw POS export into analysis-ready tables:
#
# 1. Remove report artefacts (title lines, Grand Total, cash-drawer footer) and cast numbers.
# 2. Remove client PII (customer names) so clients are identified **only** by `Customer Code`.
# 3. Normalise `Item Code` and join the Retail / Salon / Service lookup lists.
# 4. Separate paid services, prepaid package purchases/redemptions and MYR 0 promotional freebies.
# 5. Build visit baskets (sessionisation) and the one-hot basket matrix with `TransactionEncoder`.
# 6. EDA: revenue vs volume by type, the baseline Service-to-Retail attachment rate, basket sizes.
#
# > **Data privacy:** the raw CSV files stay in the local `data/` folder and must never be pushed to
# > GitHub, Kaggle or public cloud storage (`data/` is listed in `.gitignore`).
#
# All cleaning logic lives in `src/salon_utils.py`, so Phase 2, Phase 3 and the Streamlit app reuse
# exactly the same rules.

# %%
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder

import salon_utils as su
import plot_style as ps

ps.apply()
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
su.OUT.mkdir(exist_ok=True); su.FIG.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Load the raw export and inspect the report artefacts
# Each POS export starts with a blank line and a title line ("Sale Ticket Detail") before the real
# header, so we skip two rows. The first data row is a **Grand Total** row (`#` and `Item Code` are null)
# and the file ends with a cash-drawer summary. These are report decorations, not sales.

# %%
raw = su.load_raw_sales()
print("Raw shape:", raw.shape)
artefacts = raw[raw["Item Code"].isna()]
artefacts.iloc[:, :20]

# %% [markdown]
# Multi-line tickets are another trap: ticket-level columns (`Subtotal`, `Received`, payment split…)
# are only filled on the **first** line of a ticket and are `NaN` on the others. Summing them line by
# line would double count or lose revenue. We therefore keep the **line-level `Total (MYR)`** and drop the
# ticket-level columns.

# %%
raw[raw["Reference No."] == "TK00009: IN00009"][
    ["#", "Reference No.", "Item Name", "Total (MYR)", "Subtotal (MYR)", "Received (MYR)"]
]

# %% [markdown]
# ## 2. Run the cleaning pipeline
# `su.clean_sales()` performs every step and returns an audit log.

# %%
lines, audit = su.clean_sales(raw)
print(json.dumps({k: v for k, v in audit.items() if k != "line_class_counts"}, indent=2))

# %% [markdown]
# ### 2.1 PII check
# The anonymised export still contains a `Customer` column (CUST_xxxx). The brief requires clients to be
# identified **strictly** by `Customer Code`, so the column is dropped during cleaning.

# %%
assert "Customer" not in lines.columns
print("Columns kept:", list(lines.columns))
n_reg = int(lines.loc[su.valid_code(lines["CustomerCode"]), "CustomerCode"].nunique())
print(f"Registered clients (valid CS codes): {n_reg:,} (+ anonymous walk-in placeholders)")

# %% [markdown]
# ### 2.2 Item Code normalisation
# Codes were typed inconsistently (`"FFS 565"`, `Gi17` vs `GI17`, trailing spaces). We strip all whitespace
# and uppercase before joining to the lookup tables.

# %%
changed = lines.loc[lines["ItemCode"] != lines["ItemCodeRaw"], ["ItemCodeRaw", "ItemCode"]].drop_duplicates()
print(f"{audit['codes_changed_by_normalisation']} lines had a code changed by normalisation. Examples:")
changed.head(8)

# %%
match = (lines.assign(matched=lines["Catalog"].notna())
              .groupby("Type")["matched"].agg(["size", "mean"])
              .rename(columns={"size": "lines", "mean": "share matched to catalog"}))
match.sort_values("lines", ascending=False).style.format({"share matched to catalog": "{:.0%}"})

# %% [markdown]
# ### 2.3 POS `Type` codes: documented assumptions
# The export has no legend for `Type`. Besides **S** (service) and **P** (retail product) we found
# G, C, T, U, CP, CP(R), SP(R) and L. From item names and price patterns we infer the meanings below.
# **These are assumptions** (the course material does not define the codes) and are stated again in
# the Executive Report.

# %%
legend = (pd.Series(su.TYPE_LEGEND, name="Assumed meaning").to_frame()
            .join(lines["Type"].value_counts().rename("lines"))
            .join(lines.groupby("Type")["Total"].sum().rename("Total MYR")))
example = lines.groupby("Type")["ItemName"].agg(lambda x: x.value_counts().index[0]).rename("Most common item")
legend.join(example).sort_values("lines", ascending=False)

# %% [markdown]
# ### 2.4 Handling FOC, packages and freebies
# Each line is classified into one of these classes:
#
# | Class | Rule | Used in baskets? |
# |---|---|---|
# | `paid_service` | Type S, Total > 0, not a prepaid course | ✅ |
# | `package_purchase` | Type S, Total > 0 and `Prepaid = Yes` (buying a course of sessions) | ✅ (the client is in the salon) |
# | `package_redemption` | Type S, Total = 0 (prepaid session, `FOC = Yes` on a core treatment, or course usage) | ✅ (a real treatment visit) |
# | `paid_retail` | Type P/L, Total > 0 | ✅ |
# | `free_retail` | Type P/L, Total = 0 (free samples, gift-with-purchase) | ❌ promotional freebie |
# | `service_package_as_retail` | Type P line that is really a treatment course (P00058 "Harmony Facial", always sold with a G "Harmony Facial Treatment x5" line) | ❌ not a take-home product |
# | `bundle_priced_retail` | Paid P/L line priced > 2.5x its list price: the product share of a fixed-price promo set (e.g. Skin Tag Removal + Biovegetal Mask) | ❌ not an independent purchase |
# | `promo_gift` | Type G gift items | ❌ promotional freebie |
# | `bundle_admin` | Generic flexi/promo bundle lines with no specific treatment | ❌ |
# | `admin_other` | C, CP, T, U, refunds (R) | ❌ |
#
# The last two classes were found during a cross-check of the first rule results: they produced
# "perfect" rules (Lift > 100) that were really a treatment package and a promo set, not cross-sells.
#
# Why exclude MYR 0 freebies? A free mask handed out with every facial would look like a perfect
# "Facial → Mask" rule even though nobody chose to buy it. Keeping them would inflate Confidence and
# Lift and push the receptionist to "sell" something that was given away.

# %%
cls = (lines.groupby("LineClass")
            .agg(lines=("Total", "size"), total_myr=("Total", "sum"), gross_value_myr=("GrossValue", "sum"))
            .sort_values("lines", ascending=False))
cls["share_of_lines"] = cls["lines"] / cls["lines"].sum()
cls.style.format({"total_myr": "{:,.0f}", "gross_value_myr": "{:,.0f}", "share_of_lines": "{:.1%}"})

# %%
svc_lines = lines[lines["LineClass"].isin(su.SERVICE_CLASSES)]
pd.crosstab(svc_lines["LineClass"], [svc_lines["Prepaid"], svc_lines["FOC"]],
            rownames=["class"], colnames=["Prepaid", "FOC"])

# %% [markdown]
# ### 2.5 Service grouping
# There are 160+ raw service names, many being spelling variants of the same treatment
# ("OXY PICO", "OXY - PICO", "I-Oxypico"). Rules mined on raw names would split the same behaviour across
# variants, so services are mapped into **29 treatment groups** and **5 categories** (Classic Facials,
# Machine & Luxe Therapies, Body Slimming & Massage, TCM & Holistic, Other).

# %%
svc_map = (svc_lines.groupby(["ServiceCategory", "ServiceGroup"])
                    .agg(lines=("ItemName", "size"), raw_names=("ItemName", "nunique"),
                         example=("ItemName", lambda x: x.value_counts().index[0]))
                    .sort_values(["ServiceCategory", "lines"], ascending=[True, False]))
svc_map

# %% [markdown]
# ## 3. Basket construction (sessionisation)
# A basket = **one client visit = `Customer Code` + calendar date**. We compared this with grouping by
# `Reference No.`: front-desk staff often ring the treatment and the take-home product on **separate
# tickets on the same day**, so ticket-level baskets would hide real cross-sells.

# %%
sessions = su.build_sessions(lines)

def attach_rate(df_lines, key):
    b = df_lines[df_lines["LineClass"].isin(su.BASKET_CLASSES)]
    k = b[key].astype(str).agg("|".join, axis=1)
    svc = set(k[b["LineClass"].isin(su.SERVICE_CLASSES)])
    ret = set(k[b["LineClass"] == "paid_retail"])
    return len(svc), len(svc & ret), len(svc & ret) / len(svc)

cmp = pd.DataFrame(
    [attach_rate(lines, ["RefNo"]), attach_rate(lines, ["CustomerCode", "VisitDate"])],
    index=["Ticket (Reference No.)", "Visit (Customer Code + Date)"],
    columns=["service baskets", "with paid retail", "attachment rate"],
)
cmp.style.format({"attachment rate": "{:.1%}"})

# %%
n_reg_sess = int(sessions.loc[su.valid_code(sessions["CustomerCode"]), "CustomerCode"].nunique())
print(f"{len(sessions):,} visit sessions | {n_reg_sess:,} registered clients (+ walk-in tickets) | "
      f"{sessions['VisitDate'].min():%d %b %Y} to {sessions['VisitDate'].max():%d %b %Y}")
sessions.head()

# %% [markdown]
# ### 3.1 One-hot basket matrix
# Items are prefixed `S:` (service group) or `R:` (retail product) so we can later keep only
# **directed** Service → Retail rules.

# %%
te = TransactionEncoder()
basket = pd.DataFrame(te.fit(sessions["Items"]).transform(sessions["Items"]), columns=te.columns_)
basket.index = sessions["SessionID"]
print("Basket matrix:", basket.shape, f"| density = {basket.values.mean():.4f}")
basket.iloc[:5, :8]

# %% [markdown]
# The matrix is **very sparse** (well under 1% of cells are True), which matters for the choice of
# FP-Growth and `min_support` in Phase 2.
#
# ## 4. Exploratory analysis
# ### 4.1 Revenue vs transaction volume: Service vs Retail

# %%
kept = lines[lines["LineClass"].isin(["paid_service", "package_purchase", "paid_retail"])].copy()
kept["Stream"] = np.where(kept["LineClass"] == "paid_retail", "Retail", "Service")
mix = kept.groupby("Stream").agg(revenue=("Total", "sum"), lines=("Total", "size"))
mix["revenue_share"] = mix["revenue"] / mix["revenue"].sum()
mix["line_share"] = mix["lines"] / mix["lines"].sum()
mix["avg_line_value"] = mix["revenue"] / mix["lines"]
display(mix.style.format({"revenue": "MYR {:,.0f}", "revenue_share": "{:.1%}", "line_share": "{:.1%}", "avg_line_value": "MYR {:,.0f}"}))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, col, title in [(axes[0], "revenue_share", "Share of paid revenue"), (axes[1], "line_share", "Share of paid line items")]:
    vals = mix.loc[["Service", "Retail"], col]
    ax.barh(["Service", "Retail"], vals, color=[ps.SERVICE_C, ps.RETAIL_C], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", color=ps.TEXT)
    ax.set_xlim(0, 1); ax.set_title(title); ax.invert_yaxis(); ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
fig.suptitle("Services earn most of the money; retail is the smaller stream", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); ps.save(fig, su.FIG / "01_revenue_mix.png"); plt.show()

# %% [markdown]
# ### 4.2 Revenue by line class (what the POS "Total" really contains)

# %%
by_class = lines.groupby("LineClass")["Total"].sum().sort_values()
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(by_class.index, by_class.values, color=ps.SERVICE_C, height=0.6)
ax.set_title("POS revenue by line class (MYR)"); ax.xaxis.set_major_formatter(lambda x, _: f"{x/1e3:,.0f}k")
fig.tight_layout(); plt.show()

# %% [markdown]
# ### 4.3 Top-performing treatments

# %%
top_svc = (lines[lines["LineClass"].isin(su.SERVICE_CLASSES)]
           .groupby("ServiceGroup")
           .agg(revenue=("Total", "sum"), sessions=("VisitDate", "size"))
           .sort_values("revenue", ascending=False).head(10))
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(top_svc.index[::-1], top_svc["revenue"][::-1], color=ps.SERVICE_C, height=0.6)
ax.set_title("Top 10 treatment groups by revenue (MYR)")
ax.xaxis.set_major_formatter(lambda x, _: f"{x/1e3:,.0f}k")
fig.tight_layout(); ps.save(fig, su.FIG / "01_top_treatments.png"); plt.show()
top_svc

# %% [markdown]
# ### 4.4 Baseline Service-to-Retail attachment rate
# **Attachment rate = % of service visits that include at least one paid retail product.**

# %%
svc_sess = sessions[sessions["HasService"]]
baseline = svc_sess["HasRetail"].mean()
print(f"Service visits: {len(svc_sess):,}")
print(f"…with at least one paid retail product: {svc_sess['HasRetail'].sum():,}")
print(f"BASELINE ATTACHMENT RATE = {baseline:.1%}")
paid_only = svc_sess[~svc_sess["HasRedemption"] | (svc_sess["ServiceRevenue"] > 0)]
print(f"Attachment rate on visits with a paid service: {paid_only['HasRetail'].mean():.1%}")
redeem = svc_sess[svc_sess["HasRedemption"] & (svc_sess["ServiceRevenue"] == 0)]
print(f"Attachment rate on pure package-redemption visits: {redeem['HasRetail'].mean():.1%}")

# %%
# Attachment rate by service category (a visit can count in more than one category)
grp_of = lines[lines["LineClass"].isin(su.SERVICE_CLASSES)].assign(
    SessionID=lambda d: su.session_id(d))
cat_sess = grp_of[["SessionID", "ServiceCategory"]].drop_duplicates().merge(
    sessions[["SessionID", "HasRetail"]], on="SessionID")
att_cat = cat_sess.groupby("ServiceCategory")["HasRetail"].agg(["size", "mean"]).rename(
    columns={"size": "service visits", "mean": "attachment rate"}).sort_values("attachment rate")

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(att_cat.index, att_cat["attachment rate"], color=ps.RETAIL_C, height=0.55)
ax.axvline(baseline, color=ps.TEXT2, lw=1, ls="--")
ax.text(baseline, -0.75, f" overall {baseline:.1%}", color=ps.TEXT2, va="bottom", fontsize=8)
for i, (v, n) in enumerate(zip(att_cat["attachment rate"], att_cat["service visits"])):
    ax.text(v + 0.003, i, f"{v:.1%}  (n={n:,})", va="center", color=ps.TEXT, fontsize=9)
ax.set_title("Retail attachment rate by treatment category")
ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}"); ax.set_xlim(0, att_cat["attachment rate"].max() * 1.45)
fig.tight_layout(); ps.save(fig, su.FIG / "01_attach_by_category.png"); plt.show()
att_cat.style.format({"attachment rate": "{:.1%}"})

# %% [markdown]
# Body Slimming is the busiest category but almost never leads to a retail purchase, while facial and
# machine-therapy clients buy far more often. That is where cross-sell prompts should start.
#
# ### 4.5 Basket size distribution

# %%
fig, ax = plt.subplots(figsize=(7, 3))
vc = sessions["BasketSize"].clip(upper=6).value_counts().sort_index()
ax.bar([str(i) if i < 6 else "6+" for i in vc.index], vc.values, color=ps.SERVICE_C, width=0.6)
ax.set_title("Distinct items per visit"); ax.set_xlabel("items in basket"); ax.set_ylabel("visits")
fig.tight_layout(); ps.save(fig, su.FIG / "01_basket_size.png"); plt.show()
sessions["BasketSize"].describe()

# %% [markdown]
# ### 4.6 Activity over time

# %%
q = sessions.set_index("VisitDate").resample("QE").agg({"SessionID": "size", "HasRetail": "mean"})
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(q.index, q["SessionID"], color=ps.SERVICE_C, lw=2, marker="o", ms=4)
ax.set_title("Client visits per quarter"); ax.set_ylabel("visits")
fig.tight_layout(); ps.save(fig, su.FIG / "01_visits_quarter.png"); plt.show()

# %% [markdown]
# ### 4.7 Top retail products

# %%
top_ret = (lines[lines["LineClass"] == "paid_retail"].groupby("ProductName")
           .agg(units=("Qty", "sum"), revenue=("Total", "sum")).sort_values("revenue", ascending=False).head(10))
top_ret.style.format({"revenue": "MYR {:,.0f}"})

# %% [markdown]
# ## 5. Save the clean tables for Phase 2 and 3

# %%
lines.to_pickle(su.OUT / "clean_lines.pkl")
sessions.to_pickle(su.OUT / "sessions.pkl")
basket.to_pickle(su.OUT / "basket_matrix.pkl")

summary = {
    "raw_rows": audit["raw_rows"], "report_rows_removed": audit["report_rows_removed"],
    "clean_rows": audit["clean_rows"], "codes_normalised": audit["codes_changed_by_normalisation"],
    "multi_line_tickets": audit["multi_line_tickets"], "catalog_match_rate": audit["lines_matched_to_catalog"],
    "free_retail_lines_excluded": int((lines["LineClass"] == "free_retail").sum()),
    "promo_gift_lines_excluded": int((lines["LineClass"] == "promo_gift").sum()),
    "admin_lines_excluded": int(lines["LineClass"].isin(["admin_other", "bundle_admin"]).sum()),
    "package_as_retail_lines_excluded": int((lines["LineClass"] == "service_package_as_retail").sum()),
    "bundle_priced_retail_lines_excluded": int((lines["LineClass"] == "bundle_priced_retail").sum()),
    "excluded_paid_myr": {k: round(float(v), 2) for k, v in lines[lines["Total"] > 0].groupby("LineClass")["Total"].sum()
                          .drop(["paid_service", "package_purchase", "paid_retail"], errors="ignore").items()},
    "type_C_paid_myr": round(float(lines.loc[(lines["Type"] == "C") & (lines["Total"] > 0), "Total"].sum()), 2),
    "clients_valid_code": n_reg_sess,
    "top_treatments_revenue": {k: round(float(v), 2) for k, v in top_svc["revenue"].head(6).items()},
    "sessions": len(sessions), "service_sessions": int(sessions["HasService"].sum()),
    "clients": n_reg_sess,
    "raw_customer_codes": int(sessions["CustomerCode"].nunique()),
    "baseline_attachment_rate": float(baseline),
    "ticket_attachment_rate": float(cmp.iloc[0, 2]),
    "service_revenue": float(mix.loc["Service", "revenue"]), "retail_revenue": float(mix.loc["Retail", "revenue"]),
    "date_min": str(sessions["VisitDate"].min().date()), "date_max": str(sessions["VisitDate"].max().date()),
    "attach_by_category": att_cat["attachment rate"].round(4).to_dict(),
}
(su.OUT / "phase1_summary.json").write_text(json.dumps(summary, indent=2))
summary

# %% [markdown]
# ## Phase 1 takeaways
# * The raw export needed real wrangling: report rows, ticket-level NaNs, inconsistent codes and
#   ten undocumented `Type` codes.
# * Only about **1 in 12 service visits** includes a paid retail product. That is the baseline attachment rate
#   management needs to grow.
# * Facial and machine-therapy visits attach retail far more often than body-slimming visits.
# * MYR 0 freebies, gifts and admin lines are excluded from the baskets so they cannot fake cross-sell patterns.
