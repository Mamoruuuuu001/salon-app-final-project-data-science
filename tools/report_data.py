"""Collects the tables and numbers the Executive Report needs into outputs/report_data.json.

Run after the three notebooks:  python tools/report_data.py && node tools/build_report.js
Keeping the report numbers generated (not typed) stops the report drifting from the notebooks.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import salon_utils as su  # noqa: E402

OUT = ROOT / "outputs"
lines = pd.read_pickle(OUT / "clean_lines.pkl")
sessions = pd.read_pickle(OUT / "sessions.pkl")
s2r_all = pd.read_csv(OUT / "rules_service_retail.csv")
s2r = s2r_all[s2r_all["active_product"].astype(bool)].copy() if "active_product" in s2r_all.columns else s2r_all.copy()
s2s = pd.read_csv(OUT / "rules_service_service.csv")
val = pd.read_csv(OUT / "temporal_validation_rules.csv")
exp_val = pd.read_csv(OUT / "expanding_validation_rules.csv")
cat_val = pd.read_csv(OUT / "temporal_validation_categories.csv")
roi = pd.read_csv(OUT / "roi_simulation.csv")
tiers = pd.read_csv(OUT / "rfm_tiers.csv").set_index("RFM_Tier")
personas = pd.read_csv(OUT / "persona_profiles.csv")
seg = pd.read_csv(OUT / "client_segments.csv")

SHORT = {
    "Doctor Oxygen - Extraordinary Skin Repair Concentrate (30ml)": "Doctor Oxygen Repair Concentrate",
    "Smart Tone - Color Control Correction Cream SPF30 (50ml)": "Smart Tone SPF30 Cream",
    "Anti-Fatigue Eye Contour Gel (15g)": "Anti-Fatigue Eye Contour Gel",
    "Deep Cleansing Cleanser (200ml)": "Deep Cleansing Cleanser",
    "Smooth Balancing Tonic (200ml)": "Smooth Balancing Tonic",
    "6 Action Concentrate (30ml)": "6 Action Concentrate",
    "Doctor Defendo - Phenomenal Skin Protect Cream (50g)": "Doctor Defendo Protect Cream",
    "Super Oxygen - Skin Fitness Mask (50g)": "Super Oxygen Skin Fitness Mask",
    "Alpine Refreshing Toner (200ml)": "Alpine Refreshing Toner",
}
short = lambda p: SHORT.get(p, p)

STATUS = {
    "Confirmed (n>=2, lift>1.2)": "Confirmed (n≥2)",
    "Directional (n=1, lift>1.2)": "Directional (n=1)",
    "Not repeated in test": "0 in test (dropped)",
    "Treatment not offered in test window": "Treatment paused",
    "Weakened (lift <= 1.2)": "Weakened (dropped)",
}


def status_label(a, b):
    m = val[(val["If client had"] == a) & (val["Recommend"] == b)]
    em = exp_val[(exp_val["If client had"] == a) & (exp_val["Recommend"] == b)]
    fold_txt = f" · {em['expanding_consistency'].iloc[0]} folds" if len(em) and em["folds_tested"].iloc[0] > 0 else ""
    if len(m):
        base = STATUS.get(m["status"].iloc[0], m["status"].iloc[0])
        if m["status"].iloc[0] in ("Confirmed (n>=2, lift>1.2)", "Directional (n=1, lift>1.2)"):
            return base + fold_txt
        return base
    return f"Full history{fold_txt}"


# Table 1: active, statistically significant single-treatment rules (excluding rules that failed in 80/20 test),
# always including the ROI focus pairings, plus the strongest validated Service -> Service pairing.
failed_sr = set(
    val.loc[
        (val["kind"] == "Service -> Retail")
        & (val["status"].isin(["Weakened (lift <= 1.2)", "Not repeated in test"])),
        ["If client had", "Recommend"],
    ].itertuples(index=False, name=None)
)
single = s2r[(~s2r["If client had"].str.contains(r" \+ "))
             & pd.Series([(a, b) not in failed_sr for a, b in zip(s2r["If client had"], s2r["Recommend"])], index=s2r.index)].copy()
focus = set(zip(roi["Treatment"], roi["Recommended product"]))
single["focus"] = [(a, b) in focus for a, b in zip(single["If client had"], single["Recommend"])]
pick = pd.concat([single[single["focus"]].sort_values("score", ascending=False),
                  single[~single["focus"]].sort_values("score", ascending=False)])
pick = pick.drop_duplicates(["If client had", "Recommend"]).head(7)
table1 = [
    [r["If client had"], short(r["Recommend"]), int(r["count"]),
     f"{r['support']:.2%}", f"{r['confidence']:.1%} (≥{r['wilson_conf']:.1%})",
     f"{r['lift']:.1f}x", f"{r['zhangs_metric']:.2f}", status_label(r["If client had"], r["Recommend"])]
    for _, r in pick.iterrows()
]
pc = s2s[s2s["If client had"] == "Essential Post-Care Treatment"].sort_values("count", ascending=False).iloc[0]
pc_val = val[(val["If client had"] == pc["If client had"]) & (val["Recommend"] == pc["Recommend"])]
pc_st = STATUS.get(pc_val["status"].iloc[0], "Confirmed") if len(pc_val) else "Full history"
table1.append([
    "Essential Post-Care (S→S)", f"{pc['Recommend']} session", int(pc["count"]),
    f"{pc['support']:.2%}", f"{pc['confidence']:.1%} (≥{pc['wilson_conf']:.1%})",
    f"{pc['lift']:.1f}x", f"{pc['zhangs_metric']:.2f}", pc_st,
])

# Temporal validation details
sr = val[val["kind"] == "Service -> Retail"]
confirmed = sr[sr["status"] == "Confirmed (n>=2, lift>1.2)"].sort_values("test_lift", ascending=False)
directional = sr[sr["status"] == "Directional (n=1, lift>1.2)"].sort_values("test_lift", ascending=False)
not_rep = sr[sr["status"] == "Not repeated in test"]
weakened = sr[sr["status"] == "Weakened (lift <= 1.2)"]
cat_by = cat_val.groupby("Treatment category")["validated"].agg(["sum", "size"])
cat_top = cat_val[cat_val["validated"]].sort_values("test_lift", ascending=False).head(3)

# Persona table
STRATEGY = {
    "Machine & Laser Devotees": "Premium full-size repair & SPF after every laser session",
    "Classic Facial Loyalists": "Same-line home care: cleansers, toners, masks",
    "TCM Wellness Seekers": "Calming oils & Swiss Calm line, gentle entry price",
    "Body Slimming Package Regulars": "Win-back first; travel sizes & body-care add-ons",
    "Promo-Driven Bargain Seekers": "Bundle prices & member promos, not list price",
    "Retail-Only Product Shoppers": "Invite to a trial facial; replenishment reminders",
}
prow = []
for _, r in personas.iterrows():
    if r["Persona"] == "Promo-Driven Bargain Seekers":
        note = f"{r['discount']:.0%} avg. discount"
    elif r["at_risk_share"] >= 0.35 or r["champions_share"] < 0.05:
        note = f"{r['at_risk_share']:.0%} At-Risk"
    else:
        note = f"{r['champions_share']:.0%} Champions"
    prow.append([r["Persona"], int(r["clients"]), f"{r['avg_visits']:.1f}", f"MYR {r['avg_spend']:,.0f}",
                 f"{r['retail_ratio']:.0%}", f"{r['package_ratio']:.0%}", note, STRATEGY.get(r["Persona"], "")])
body = personas.set_index("Persona").loc["Body Slimming Package Regulars"]

kept = lines[lines["LineClass"].isin(["paid_service", "package_purchase", "paid_retail"])]
p3 = json.loads((OUT / "phase3_summary.json").read_text())
data = {
    "table1": table1,
    "table1_lift_min": float(pick["lift"].min()),
    "table1_lift_max": float(pick["lift"].max()),
    "n_products": int(lines.loc[lines["LineClass"] == "paid_retail", "ProductName"].nunique()),
    "retail_line_share": float((kept["LineClass"] == "paid_retail").mean()),
    "visits_with_both": int((sessions["HasService"] & sessions["HasRetail"]).sum()),
    "test_visit_share": p3["test_visits"] / (p3["train_visits"] + p3["test_visits"]),
    "confirmed_rules": [[r["If client had"], short(r["Recommend"]), int(r["test_count"]), round(float(r["test_lift"]), 1)]
                        for _, r in confirmed.iterrows()],
    "directional_rules": [[r["If client had"], short(r["Recommend"]), int(r["test_count"]), round(float(r["test_lift"]), 1)]
                          for _, r in directional.iterrows()],
    "n_not_repeated": int(len(not_rep)),
    "n_weakened": int(len(weakened)),
    "cat_by": {k: [int(v["sum"]), int(v["size"])] for k, v in cat_by.iterrows()},
    "cat_top": [[r["Treatment category"], r["Product line"], int(r["test_count"]), round(float(r["test_lift"]), 1)]
                for _, r in cat_top.iterrows()],
    "persona_rows": prow,
    "body_at_risk_share": float(body["at_risk_share"]),
    "tiers": {k: {"clients": int(v["clients"]), "rev": float(v["share_of_revenue"]), "cl": float(v["share_of_clients"]),
                  "recency": float(v["avg_recency_days"])} for k, v in tiers.iterrows()},
    "total_net_monetary": float(tiers["total_spend"].sum()),
    "rfm_skew": {k: round(float(v), 1) for k, v in seg[["Frequency", "Monetary"]].skew().items()},
    "roi_pairs": [[r["Treatment"], short(r["Recommended product"])] for _, r in roi.iterrows()],
    "roi_elig_recent": float(roi["Eligible visits / qtr (recent)"].sum()),
    "roi_elig_hist": float(roi["Eligible visits / qtr (hist. avg)"].sum()),
    "roi_conv_min": float(roi["Baseline conversion"].min()),
    "roi_conv_max": float(roi["Baseline conversion"].max()),
}
(OUT / "report_data.json").write_text(json.dumps(data, indent=2))
print(json.dumps(data, indent=1)[:3000])
