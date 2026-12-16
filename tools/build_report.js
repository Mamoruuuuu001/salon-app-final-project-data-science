// Builds report/Executive_Report.docx  (run: python tools/report_data.py && node tools/build_report.js)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "outputs", "figures");
const OUTDIR = path.join(ROOT, "report");
fs.mkdirSync(OUTDIR, { recursive: true });

const teamCfgPath = path.join(__dirname, "team_config.json");
const teamCfg = fs.existsSync(teamCfgPath) ? JSON.parse(fs.readFileSync(teamCfgPath, "utf8")) : {};
const filledMembers = (teamCfg.members || []).map((m) => m.name && m.name.trim()).filter(Boolean);
const groupText = filledMembers.length ? filledMembers.join(", ") : (teamCfg.group_label || "Data Science Team");

const p1 = JSON.parse(fs.readFileSync(path.join(ROOT, "outputs", "phase1_summary.json")));
const p2 = JSON.parse(fs.readFileSync(path.join(ROOT, "outputs", "phase2_summary.json")));
const p3 = JSON.parse(fs.readFileSync(path.join(ROOT, "outputs", "phase3_summary.json")));
const rd = JSON.parse(fs.readFileSync(path.join(ROOT, "outputs", "report_data.json")));

const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const myr = (x) => "MYR " + Math.round(x).toLocaleString("en-US");

const FONT = "Arial";
const ACCENT = "1F5FA8";

// ---------- helpers ----------
const runs = (text, base = {}) => {
  return text.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/).filter(Boolean).map((t) => {
    if (t.startsWith("**") && t.endsWith("**")) return new TextRun({ text: t.slice(2, -2), bold: true, ...base });
    if (t.startsWith("*") && t.endsWith("*")) return new TextRun({ text: t.slice(1, -1), italics: true, ...base });
    if (t.startsWith("`") && t.endsWith("`")) return new TextRun({ text: t.slice(1, -1), ...base });
    return new TextRun({ text: t, ...base });
  });
};
const P = (text, opts = {}) => new Paragraph({ children: runs(text, opts.run || {}), spacing: { after: 90, line: 256 }, ...opts.para });
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const B = (text, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(text), spacing: { after: 55, line: 248 } });
const N = (text) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(text), spacing: { after: 70, line: 248 } });
const Cap = (text) => new Paragraph({ children: [new TextRun({ text, italics: true, size: 17, color: "555555" })], spacing: { after: 140 }, alignment: AlignmentType.LEFT });

function imgRun(file, widthPx) {
  const buf = fs.readFileSync(path.join(FIG, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const height = Math.round((widthPx * h) / w);
  return new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height } });
}

function Img(file, widthPx, caption) {
  const out = [new Paragraph({ children: [imgRun(file, widthPx)], spacing: { before: 40, after: 30 }, alignment: AlignmentType.CENTER })];
  if (caption) out.push(Cap(caption));
  return out;
}

function TwoImgs(file1, w1, file2, w2, caption) {
  const noBorder = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const nb = { top: noBorder, bottom: noBorder, left: noBorder, right: noBorder };
  const tbl = new Table({
    width: { size: 9026, type: WidthType.DXA },
    columnWidths: [4513, 4513],
    rows: [new TableRow({
      children: [
        new TableCell({ borders: nb, width: { size: 4513, type: WidthType.DXA }, children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [imgRun(file1, w1)] })] }),
        new TableCell({ borders: nb, width: { size: 4513, type: WidthType.DXA }, children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [imgRun(file2, w2)] })] }),
      ],
    })],
  });
  return [tbl, Cap(caption)];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "C9CED6" };
const borders = { top: border, bottom: border, left: border, right: border };
function T(headers, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, i, header) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: header ? { fill: "E8EEF6", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 45, bottom: 45, left: 80, right: 80 },
    children: [new Paragraph({ children: runs(String(text), { size: 16.5, bold: header }), alignment: i > 0 && opts.rightAlign && opts.rightAlign.includes(i) ? AlignmentType.RIGHT : AlignmentType.LEFT })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, i, false)) }))],
  });
}

// ---------- content ----------
const base = p1.baseline_attachment_rate;
const broad = p3.broad;
const children = [];
const retShare = p1.retail_revenue / (p1.retail_revenue + p1.service_revenue);
const ac = p1.attach_by_category;
const ex = p1.excluded_paid_myr;
const exTotal = Object.values(ex).reduce((a, b) => a + b, 0);
const tr = rd.tiers;
const bGain = (i) => broad[i]["gain MYR / qtr"];
const upl = (x) => Math.round(100 * x / p3.retail_run_rate_q);
const top = Object.keys(p1.top_treatments_revenue);
const cr = rd.confirmed_rules;
const dr = rd.directional_rules;
const cb = rd.cat_by;

children.push(new Paragraph({ children: [new TextRun({ text: "Turning Treatments into Take-Home Sales", bold: true, size: 35, font: FONT, color: ACCENT })], spacing: { after: 50 } }));
children.push(new Paragraph({ children: [new TextRun({ text: "Executive Report: Service-to-Retail Cross-Sell & Client Segmentation for a Full-Service Beauty Salon", size: 21, color: "333333" })], spacing: { after: 50 } }));
children.push(new Paragraph({ children: [new TextRun({ text: `Data Science Final Project  ·  Group: ${groupText}  ·  December 2026`, size: 18, color: "666666" })], spacing: { after: 180 },
  border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: ACCENT, space: 4 } } }));

// 1. Executive summary
children.push(H1("1. Executive Summary & Headline Recommendations"));
children.push(P(`**The problem.** Over ${p1.date_min.slice(0, 4)}–${p1.date_max.slice(0, 4)} the salon recorded ${p1.service_sessions.toLocaleString("en-US")} treatment visits from ${p1.clients_valid_code.toLocaleString("en-US")} registered clients, yet only **${pct(base)} of treatment visits** included a paid take-home product (the Service-to-Retail attachment rate). Retail already contributes ${pct(retShare, 0)} of direct service+retail revenue without consuming therapist hours (the POS lacks product cost data to compute net gross margin). Facial and machine-therapy visits attach retail **${Math.round(100 * ac["Machine & Luxe Therapies"])}–${Math.round(100 * ac["Classic Facials"])}% of the time**, whereas body-slimming visits attach only ${pct(ac["Body Slimming & Massage"])}.`));
children.push(P(`**The opportunity.** Using FP-Growth association rules filtered by **Fisher's exact test (Benjamini–Hochberg FDR q < 0.05)**, **Wilson 95% confidence floors** and temporal holdout checks, we identified active treatment-to-product pairings (Lift ${rd.table1_lift_min.toFixed(1)}x to ${rd.table1_lift_max.toFixed(1)}x) and built a Streamlit **Front-Desk Checkout Assistant** that displays the right product, price and persona-tailored script at payment.`));
children.push(P("**Top 3 recommendations for next quarter**", { para: { spacing: { after: 50 } } }));
children.push(new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(`**Make checkout prompts mandatory after facial and machine visits.** Lead with temporally supported pairings (*Picojoie Laser → Doctor Oxygen Repair Concentrate*, *Eye Treatment → Anti-Fatigue Eye Contour Gel*, *Picojoie Laser → Smooth Balancing Tonic*) backed by validated category lines (*Sun Protection Care*, *Swissceuticals*, *Toners*). On recent facial/machine volume, a **conservative +5 percentage-point** prompt conversion on non-buying visits yields **${myr(bGain(0))}/quarter** (+${upl(bGain(0))}% on the ${myr(p3.retail_run_rate_q)} quarterly retail run-rate), scaling to **${myr(bGain(1))}–${myr(bGain(2))}/quarter** at the +10–15 pp target benchmark (${myr(bGain(4))}–${myr(bGain(5))} at historical visit volume).`), spacing: { after: 65, line: 248 } }));
children.push(new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs("**Launch two counter & social-media bundles.** *“Laser Glow Kit”* (Picojoie Laser + Doctor Oxygen Repair Concentrate, confirmed out-of-sample at Lift 5.0x) and *“Bright Eyes Ritual”* (Eye Treatment + Anti-Fatigue Eye Gel, held across 3/3 expanding windows), plus a category-level *“Post-Laser SPF Add-On”* (any machine laser session + Sun Protection Care line, test Lift 2.5x). The salon's existing fixed-price *Skin Tag + Biovegetal Mask* set sold 10 times, proving bundle appetite."), spacing: { after: 65, line: 248 } }));
children.push(new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(`**Prioritise At-Risk Regular win-backs, starting with Body Slimming Package Regulars.** Under a 180-day active recency threshold, ${tr["At-Risk Regulars"].clients} formerly frequent high-value clients (${pct(tr["At-Risk Regulars"].rev, 0)} of historical net cash spend) have been absent >1 year (${(tr["At-Risk Regulars"].recency / 365).toFixed(1)} years on average), including ${pct(rd.body_at_risk_share, 0)} of the Body Slimming persona. A 30-day complimentary add-on + travel-size skincare gift targets the largest pool of lapsed spend.`), spacing: { after: 65, line: 248 } }));

// 2. Baseline & hygiene
children.push(H1("2. Business Baseline & POS Data Hygiene"));
children.push(H2("2.1 Revenue, top treatments and attachment mix"));
children.push(P(`Specific treatments generate **${myr(p1.service_revenue)} (${pct(1 - retShare, 0)})** and paid retail **${myr(p1.retail_revenue)} (${pct(retShare, 0)})** (${pct(rd.retail_line_share, 0)} of paid lines). Top revenue drivers are ${top.slice(0, 5).join(", ")} and ${top[5]}. A further ${myr(exTotal)} of positive lines represent generic memberships/packages (${myr(ex.admin_other)} Type C + ${myr(ex.bundle_admin)} flexi bundles), a facial course coded as retail (${myr(ex.service_package_as_retail)}) and promo-set product shares (${myr(ex.bundle_priced_retail)}); these are excluded from item baskets to prevent false rules, while net POS cash paid (**${myr(rd.total_net_monetary)}** after Type U wallet redemptions and refunds) is retained in client-level RFM spend.`));
children.push(...TwoImgs("01_revenue_mix.png", 295, "01_top_treatments.png", 295, "Figure 1. Left: paid service vs. retail revenue and line share. Right: top 10 treatment groups by revenue (MYR)."));
children.push(...Img("01_attach_by_category.png", 400, `Figure 2. Retail attachment rate by treatment category (overall baseline ${pct(base)} across ${p1.service_sessions.toLocaleString("en-US")} service visits).`));
children.push(H2("2.2 Data audit highlights (non-technical)"));
children.push(B(`**Report artefacts & multi-line tickets.** Removed 5 summary/footer rows; used line-level totals because ticket totals appear only on the first row of ${p1.multi_line_tickets.toLocaleString("en-US")} multi-line tickets.`));
children.push(B(`**Code normalisation.** Stripping spaces and upper-casing fixed ${p1.codes_normalised} lines (e.g. “FFS 565”, “Gi17”), achieving a ${pct(p1.catalog_match_rate, 0)} catalogue match rate.`));
children.push(B(`**Packages, freebies & mis-coded items.** Kept MYR 0 package redemptions as real counter visits, but excluded ${p1.free_retail_lines_excluded} free retail samples, ${p1.promo_gift_lines_excluded} Type G gifts, ${p1.admin_lines_excluded} admin/wallet/refund lines, ${p1.package_as_retail_lines_excluded} “Harmony Facial” course lines coded as Type P, and ${p1.bundle_priced_retail_lines_excluded} promo-set lines priced >2.5x list.`));
children.push(B(`**Visit-level sessionisation & privacy.** Grouping by Customer Code + date (keeping anonymous walk-ins on separate tickets) lifts measured attachment from ${pct(p1.ticket_attachment_rate)} (per ticket) to ${pct(base)} (per visit). Customer names were stripped in Phase 1; all outputs use anonymised CS codes only.`));

// 3. Cross-sell findings
children.push(H1("3. Service-to-Retail Cross-Sell Findings"));
children.push(P(`FP-Growth was run on ${p1.service_sessions.toLocaleString("en-US")} service visits across ${rd.n_products} retail products. Because textbook 1–5% support returns zero cross-sell rules, we used **min_support = 0.1%** backed by five statistical guards: **≥4 visits**, **≥3 distinct clients**, **Lift > 1.2**, **Zhang's metric > 0**, and one-sided **Fisher's exact test with Benjamini–Hochberg FDR q < 0.05** (which removes 2 noisy borderline pairings). To stop rare 4-visit items from outranking 10-visit pairings, rules are ranked by **Empirical-Bayes smoothed Lift × Wilson 95% confidence lower bound**, and discontinued items with zero sales in the last 4 quarters (*Fair Skin Facial → Glow & Fair Limited Edition Set*, last sold Apr 2023) are excluded from live prompts.`));
children.push(P("**Reading the metrics:** **Lift** compares purchase likelihood after Treatment X vs. an average treatment visit; **Confidence (≥95% floor)** shows observed visit conversion and its Wilson lower bound; **Zhang's metric** near +1 indicates dedicated pairing rather than generic popularity."));
children.push(T(["Client had…", "Recommend", "Visits", "Support", "Conf. (95% floor)", "Lift", "Zhang", "Temporal check"], rd.table1,
  [1580, 1980, 560, 740, 1220, 620, 620, 1706], { rightAlign: [2, 3, 4, 5, 6] }));
children.push(Cap("Table 1. Top active, FDR-significant (q < 0.05) non-contradicted Service → Retail pairings (plus top Service → Service pairing)."));
children.push(P("**Service → Service:** *Essential Post-Care* accompanies an *Oxy-Pico Laser* session in 86.7% of its visits (26 visits, 22 clients, Lift 8.5x, confirmed out-of-sample). Earlier *HIFU + Classic Wellness Facial* pairings weakened in recent months and are filtered out of app prompts."));
children.push(H2("3.1 Temporal validation proof (80/20 holdout & 3-fold expanding windows)"));
const rs = p3.retention.find((r) => r.kind === "Service -> Retail");
children.push(P(`Rules mined on the **first 80% of dates (to ${p3.cutoff})** were evaluated on the **final 20%** (${p3.test_visits} visits, ${pct(rd.test_visit_share, 0)} of history due to lower 2025 footfall). Because a single test purchase can occur by chance, we require **test_count ≥ 2 and Lift > 1.2** for strict confirmation. Among ${rs["testable rules"]} testable Service → Retail train rules, **1 achieved multi-visit confirmation** (*${cr[0][0]} → ${cr[0][1]}*, n=${cr[0][2]}, test Lift ${cr[0][3].toFixed(1)}x) and **2 showed positive directional Lift (n=1)** (*${dr.map((r) => `${r[0]} → ${r[1]}, Lift ${r[3].toFixed(1)}x`).join("; ")}*), also recurring in **2/3 to 3/3 expanding chronological windows**. Conversely, ${rd.n_not_repeated} rules failed to repeat (including *Oxy-Pico → Smart Tone SPF*, 0/32 visits, and *Picojoie → Super Oxygen Mask*, 0/22 visits, both dropped from ROI and app product rules). At **category level**, **${p3.category_validated} of ${p3.category_total}** pairings met the n≥2 confirmation bar—led by **Machine & Luxe Therapies (${cb["Machine & Luxe Therapies"][0]} of ${cb["Machine & Luxe Therapies"][1]})** and **TCM (${cb["TCM & Holistic"][0]} of ${cb["TCM & Holistic"][1]})**, versus only **${cb["Classic Facials"][0]} of ${cb["Classic Facials"][1]}** for Classic Facials. Category-level machine/laser cross-selling is genuinely stable; sparse product-level rules are monitored quarterly.`));
children.push(...Img("03_temporal_validation.png", 335, "Figure 3. Out-of-sample Lift in the unseen 20% test window vs. training Lift (marker size reflects test co-occurrences)."));

// 4. Personas
children.push(H1("4. Client Personas & Value Segmentation"));
children.push(P(`Raw RFM is heavily right-skewed (Monetary skew ${rd.rfm_skew.Monetary}, Frequency ${rd.rfm_skew.Frequency}) with strong rank collinearity (Spearman r = ${p2.spearman_FM.toFixed(2)}, log-Pearson r = ${p2.log_pearson_FM.toFixed(2)}—slightly below 0.8 because package clients make multiple MYR 0 redemption visits per upfront payment). We therefore separated **Layer 1: deterministic RFM tiers** (\`pd.qcut\` quartiles anchored by a **fixed ${p2.active_recency_days}-day active window** so Champions average **${Math.round(tr.Champions.recency)} days** since last visit rather than ~10 months under pure quartile ranks) from **Layer 2: behavioural KMeans personas** (\`log1p\` Avg_Ticket + \`StandardScaler\` + \`KMeans\`). Category shares use **treatment line counts rather than MYR spend** so MYR 0 package redemptions remain visible. At **k = ${p2.k}** (best silhouette **${p2.silhouette.toFixed(2)}** across k=3–8), clusters represent **continuum archetypes** with high partition stability (**Adjusted Rand Index = ${p2.ari_seeds.toFixed(2)} across seeds, ${p2.ari_bootstrap.toFixed(2)} across 100 bootstrap resamples**).`));
children.push(T(["Persona", "Clients", "Visits", "Avg net spend", "Retail", "Pkg.", "RFM note", "Checkout strategy"], rd.persona_rows,
  [1650, 700, 620, 1020, 620, 740, 1176, 2500], { rightAlign: [1, 2, 3, 4, 5] }));
children.push(Cap("Table 2. Behavioural KMeans personas combined with full-spend deterministic RFM value tiers."));
const t = (k) => tr[k].clients;
children.push(P(`**RFM tiers (${myr(rd.total_net_monetary)} net spend):** **Champions** (${t("Champions")} active ≤180d clients, avg recency ${Math.round(tr.Champions.recency)}d, ${pct(tr.Champions.rev, 0)} of revenue), **Promising Regulars** (${t("Promising Regulars")}, 6–12m cooling or lower-spend active repeats, ${pct(tr["Promising Regulars"].rev, 0)}), **At-Risk Regulars** (${t("At-Risk Regulars")} high-spend repeats absent >1yr, ${pct(tr["At-Risk Regulars"].rev, 0)}), **Hibernating Occasionals** (${t("Hibernating Occasionals")}), **New Clients** (${t("New Clients")}, 1 visit ≤180d) and **One-Time Walk-Ins** (${t("One-Time Walk-Ins")}, ${pct(tr["One-Time Walk-Ins"].cl, 0)} of clients, ${pct(tr["One-Time Walk-Ins"].rev, 0)} of revenue).`));

// 5. Actions, ROI
children.push(H1("5. Actionable Recommendations, Revenue Simulation & Checkout Tool"));
children.push(H2("5.1 Front-desk checkout protocol, bundles & retention"));
children.push(B("**Checkout Assistant workflow:** Receptionists enter the Customer Code and today's treatment(s). The app flags **Champion (≤180d)** or **At-Risk (>1yr)** status, filters out discontinued/unvalidated rules, ranks top 1–3 products using persona price/affinity weights, and supplies a ready-to-read script plus next-booking upgrade."));
children.push(B("**Bundles & win-backs:** Promote *Laser Glow Kit* (Picojoie + Doctor Oxygen), *Bright Eyes Ritual* (Eye Treatment + Eye Gel) and category-backed *Post-Laser SPF* add-ons; pre-book *Essential Post-Care* with Oxy-Pico courses; send 30-day WhatsApp add-on + travel-size win-back offers to the 240 At-Risk Regulars and 6-week second-visit vouchers to New Clients."));
children.push(...Img("app_annotated.png", 470, "Figure 4. Checkout Assistant for Champion client CS00004 after Picojoie Laser: (1) persona, tier & recency, (2) Champion alert, (3) temporally confirmed #1 product & price, (4) Lift, Confidence (95% floor) & Zhang strength, (5) persona-tailored script."));
children.push(H2("5.2 Incremental gross revenue simulation (with 95% bootstrap CIs)"));
const fc = p3.focus_ci;
const roiRows = [
  [
    `${rd.roi_pairs.length} non-contradicted focus pairings: ${rd.roi_pairs.map((r) => r[0]).join(", ")}`,
    `${Math.round(rd.roi_elig_recent)} / qtr (recent) · ${Math.round(rd.roi_elig_hist)} / qtr (typical)`,
    `${(100 * rd.roi_conv_min).toFixed(1)}–${(100 * rd.roi_conv_max).toFixed(1)}%`,
    `${myr(p3.roi_recent_5)} (CI ${Math.round(fc.recent_5[0])}–${Math.round(fc.recent_5[1])}) · Typ: ${myr(p3.roi_hist_5)}`,
    `${myr(p3.roi_recent_10)}–${myr(p3.roi_recent_15)} · Typ: ${myr(p3.roi_hist_10)}–${myr(p3.roi_hist_15)}`,
  ],
  [
    "All facial + machine visits (full app incl. validated category fallback)",
    `${Math.round(broad[0]["eligible facial + machine visits / qtr"])} / qtr (recent) · ${Math.round(broad[3]["eligible facial + machine visits / qtr"])} / qtr (typical)`,
    pct(broad[0]["current attachment"]),
    `${myr(bGain(0))} (CI ${Math.round(broad[0].ci95_low)}–${Math.round(broad[0].ci95_high)}) · Typ: ${myr(bGain(3))}`,
    `${myr(bGain(1))}–${myr(bGain(2))} · Typ: ${myr(bGain(4))}–${myr(bGain(5))}`,
  ],
];
children.push(T(["Scenario (overlapping — do not sum)", "Eligible visits", "Base conv.", "Conservative (+5 pp, 95% CI)", "Target (+10–15 pp)"], roiRows,
  [2450, 1550, 926, 2050, 2050]));
children.push(Cap("Table 3. Projected quarterly gross retail revenue gain (MYR) on currently non-buying visits (2,000-rep bootstrap 95% CI shown for +5 pp recent)."));
children.push(P(`**Assumptions & limitations.** Because single-product baseline conversion is 1.8–4.0%, converting +10–15% of non-buyers (+10–15 pp) represents a 3–8x jump—an ambitious target benchmark—so **+5 pp** is reported as the realistic conservative floor. Figures are **gross retail revenue** (not net profit ROI, as POS cost fields are MYR 0), using median net paid prices or the ${myr(broad[0]["median retail basket (MYR)"])} median retail basket against the ${myr(p3.retail_run_rate_q)}/quarter retail run-rate. Cross-sell history is sparse (${rd.visits_with_both} joint visits) and 2025 traffic is below 2022; next steps are entering supplier COGS in the POS, enforcing dedicated package codes, and logging receptionist prompt acceptance for quarterly retraining.`));

const doc = new Document({
  creator: "Data Science Group",
  title: "Executive Report: Salon Cross-Sell & Segmentation",
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 25, bold: true, color: ACCENT }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 21, bold: true, color: "333333" }, paragraph: { spacing: { before: 120, after: 50 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 340, hanging: 220 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 340, hanging: 280 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 980, bottom: 980, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "Salon Cross-Sell & Segmentation  ·  ", size: 16, color: "888888" }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "888888" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(OUTDIR, "Executive_Report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
