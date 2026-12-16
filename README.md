# Beauty Salon Service-to-Retail Cross-Sell & Client Segmentation

Final project for Data Science. Everything is reproducible from the raw POS exports.

Instructor: Prof. Loke Kar Seng

Made by Group 7
Members:

M11515801 Nickholas

M11409804 Antonius Yabes Sieman

M11501817 Ryggo Maulana Putra

M11401010 黃若翔

M11501002 馮莉芸

## Folder layout
```
data/                 raw POS CSV exports (PRIVATE: do not upload anywhere public)
src/salon_utils.py    shared cleaning, service grouping and sessionisation logic
src/plot_style.py     chart styling
src/app_ui.py         wording, score levels and card design for the app
assets/icons/         app icons (see Credits)
notebooks/            01 cleaning + EDA, 02 rules + segmentation, 03 validation + ROI (executed, with outputs)
notebooks_src/        plain-Python sources of the notebooks (tools/build_notebooks.py converts them)
outputs/              rule tables, segments, summaries, figures (created by the notebooks)
app.py                Streamlit Front-Desk Checkout Assistant
archive/              the app as it was before the December 2026 redesign
tests/                checks for the app
run_all.sh            rebuilds and runs all three notebooks in order
```

## How to run
```bash
pip install -r requirements.txt
./run_all.sh                 # or open notebooks/01 -> 02 -> 03 in Jupyter and Run All
streamlit run app.py         # opens the Checkout Assistant in the browser (this computer only)
                             # light or dark: follows the browser, or choose in the menu at the top right
python -m unittest discover -s tests   # checks the app and that its recommendations are unchanged
python tools/report_data.py && node tools/build_report.js   # rebuilds report/Executive_Report.docx from the outputs
node tools/build_task_table.js                              # rebuilds report/Task_Distribution.docx from tools/team_config.json
```
Deep link for demos: `http://localhost:8501/?code=CS00004&services=Picojoie Laser`

## Data privacy
* The `Customer` (name/alias) column is dropped in Phase 1. Clients appear only as anonymised `Customer Code`.
* `data/` and client-level outputs are listed in `.gitignore`. Never push them to GitHub, Kaggle or public cloud storage.

## Key assumptions
* POS `Type` codes have no legend. S = service and P/L = retail are used. G, C, CP, T, U and (R) refund lines
  are treated as gifts, packages, coupons, complimentary items or refunds and excluded from baskets (see Phase 1, section 2.3).
* Two kinds of "retail" lines are not take-home purchases and are excluded: P00058 "Harmony Facial" (a facial
  treatment course rung with a product code) and paid product lines priced more than 2.5x their list price
  (the product share of a fixed-price promo set, e.g. Skin Tag Removal + Biovegetal Mask).
* Basket = one client visit (Customer Code + date), because treatment and product are often rung on separate tickets.
* Product cost is MYR 0 for most items in the POS lists, so ROI is revenue-based, not margin-based.

## Credits
Icons from [Arcticons](https://arcticons.com/), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
with thicker lines. Details in `assets/icons/LICENSE.md`.

