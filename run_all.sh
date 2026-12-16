#!/usr/bin/env bash
# Rebuild and execute all notebooks in order (Phase 1 -> 2 -> 3).
set -e
cd "$(dirname "$0")"
python3 tools/build_notebooks.py
cd notebooks
for nb in 01_data_cleaning_eda 02_rules_segmentation 03_validation_roi; do
  jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
echo "Done. Launch the app with: streamlit run app.py"
