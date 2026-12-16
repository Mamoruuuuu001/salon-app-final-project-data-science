// Builds report/Task_Distribution.docx from tools/team_config.json
const fs = require("fs"), path = require("path");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle } = require("docx");

const cfgPath = path.join(__dirname, "team_config.json");
const cfg = fs.existsSync(cfgPath) ? JSON.parse(fs.readFileSync(cfgPath, "utf8")) : {};

const tasks = [
  ["Phase 1", "Data cleaning, PII removal, Item Code normalisation, FOC/package/freebie handling", "01_data_cleaning_eda.ipynb"],
  ["Phase 1", "Sessionisation, basket matrix and EDA charts (revenue mix, attachment rate, basket size)", "01_data_cleaning_eda.ipynb"],
  ["Phase 2A", "FP-Growth mining, min_support selection, Fisher/FDR & Wilson ranking, S->R / S->S rules", "02_rules_segmentation.ipynb"],
  ["Phase 2B", "Full-spend RFM (180d active cap), behavioural features, KMeans pipeline & ARI stability", "02_rules_segmentation.ipynb"],
  ["Phase 3", "80/20 temporal holdout (n>=2 confirmation) & 3-fold expanding-window validation", "03_validation_roi.ipynb"],
  ["Phase 3", "Incremental gross revenue simulation (+5/+10/+15 pp) with 95% bootstrap CIs", "03_validation_roi.ipynb"],
  ["App", "Streamlit Front-Desk Checkout Assistant (app.py), validation guards, requirements.txt, README", "app.py"],
  ["Report", "Executive Report (sections 1-5), figures and annotated screenshots", "Executive_Report.docx"],
  ["Presentation", "Slides, 8-minute script, live demo recording, Moodle forum post", "Video link"],
  ["Coordination", "Integration, proofreading, final .zip submission", "Final .zip"],
];

const W = [1300, 3700, 2000, 1300, 1000];
const b = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const cell = (t, i, h) => new TableCell({
  width: { size: W[i], type: WidthType.DXA },
  borders: { top: b, bottom: b, left: b, right: b },
  shading: h ? { fill: "E8EEF6", type: ShadingType.CLEAR, color: "auto" } : undefined,
  margins: { top: 60, bottom: 60, left: 90, right: 90 },
  children: [new Paragraph({ children: [new TextRun({ text: String(t || ""), bold: h, size: 19, font: "Arial" })] })],
});

const assign = cfg.task_assignments || [];
const rows = [
  new TableRow({ tableHeader: true, children: ["Phase", "Task", "Deliverable", "Member(s)", "Share %"].map((t, i) => cell(t, i, true)) }),
  ...tasks.map((r, idx) => {
    const a = assign[idx] || {};
    return new TableRow({ children: [...r, a.members || "", a.share || ""].map((t, i) => cell(t, i, false)) });
  }),
];

const memberList = (cfg.members && cfg.members.length) ? cfg.members : [{}, {}, {}, {}];
const mCell = (t, h) => new TableCell({
  width: { size: 3100, type: WidthType.DXA },
  borders: { top: b, bottom: b, left: b, right: b },
  shading: h ? { fill: "E8EEF6", type: ShadingType.CLEAR, color: "auto" } : undefined,
  margins: { top: 60, bottom: 60, left: 90, right: 90 },
  children: [new Paragraph({ children: [new TextRun({ text: String(t || ""), bold: h, size: 19, font: "Arial" })] })],
});

const members = new Table({
  width: { size: 9300, type: WidthType.DXA },
  columnWidths: [3100, 3100, 3100],
  rows: [
    new TableRow({ children: ["Member name", "Student ID", "Overall contribution %"].map((t) => mCell(t, true)) }),
    ...memberList.map((m) => new TableRow({ children: [m.name || "", m.student_id || "", m.contribution || ""].map((t) => mCell(t, false)) })),
  ],
});

const doc = new Document({
  styles: { default: { document: { run: { font: "Arial", size: 21 } } } },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1200, bottom: 1200, left: 1300, right: 1300 } } },
    children: [
      new Paragraph({ children: [new TextRun({ text: "Distribution of Tasks", bold: true, size: 32, color: "1F5FA8" })], spacing: { after: 80 } }),
      new Paragraph({ children: [new TextRun({ text: "Beauty Salon Service-to-Retail Cross-Sell & Client Segmentation · Data Science Final Project", size: 19, color: "555555" })], spacing: { after: 240 } }),
      members,
      new Paragraph({ children: [], spacing: { after: 240 } }),
      new Table({ width: { size: 9300, type: WidthType.DXA }, columnWidths: W, rows }),
    ],
  }],
});

Packer.toBuffer(doc).then((x) => {
  const out = path.join(__dirname, "..", "report", "Task_Distribution.docx");
  fs.writeFileSync(out, x);
  console.log("wrote", out);
});
