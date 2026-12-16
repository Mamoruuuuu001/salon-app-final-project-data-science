"""The redesign must not change what the app recommends."""
import random
import unittest
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["Recommend", "lift", "confidence", "zhangs_metric", "price", "final_score"]


def load_engine(path: Path) -> dict:
    """Run the data and recommendation part of an app file, without its page."""
    source = path.read_text(encoding="utf-8").split("# UI")[0]
    namespace = {"__file__": str(ROOT / "app.py"), "__name__": "engine"}
    original = st.cache_data
    st.cache_data = lambda f: f
    try:
        exec(compile(source, str(path), "exec"), namespace)
    finally:
        st.cache_data = original
    return namespace


class SameRecommendations(unittest.TestCase):
    def test_same_recommendations(self):
        old = load_engine(ROOT / "archive" / "app_before_redesign.py")
        new = load_engine(ROOT / "app.py")
        treatments = list(old["svc_counts"].index)
        self.assertEqual(treatments, list(new["svc_counts"].index))
        self.assertEqual(len(treatments), 29)
        rng = random.Random(0)
        selections = [[t] for t in treatments] + [rng.sample(treatments, 2) for _ in range(40)]
        compared = 0
        for selection in selections:
            for persona in ["(unknown)"] + old["PERSONAS"]:
                a = old["recommend"](selection, persona, 3)
                b = new["recommend"](selection, persona, 3)
                self.assertEqual(len(a), len(b), (selection, persona))
                if len(a):
                    pd.testing.assert_frame_equal(a[COLUMNS].reset_index(drop=True), b[COLUMNS].reset_index(drop=True))
                    compared += len(a)
        self.assertGreater(compared, 300)


if __name__ == "__main__":
    unittest.main()
