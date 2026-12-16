import sys
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import app_ui as ui  # noqa: E402

CODES = ["CS00002", "CS00004", "CS00027"]
SCORES = {"lift": 2.3066, "confidence": 0.026, "zhang": 0.652}
MEANINGS = {"lift": "lift words", "confidence": "confidence words", "zhang": "zhang words"}


class Logic(unittest.TestCase):
    def test_find_code(self):
        for text in ("4", "004", "cs00004", "CS00004", " cs 00004 "):
            self.assertEqual(ui.find_code(text, CODES), "CS00004", text)
        for text in ("", "0", "CS", "99999", "abc", "²", "🙂", "4x"):
            self.assertIsNone(ui.find_code(text, CODES), text)

    def test_levels_at_the_cut_offs(self):
        def levels(metric, values):
            return [ui.level(metric, v) for v in values]
        expected = ["High", "High", "Medium", "Medium", "Low"]
        self.assertEqual(levels("lift", (4.0, 3.96, 3.94, 2.0, 1.94)), expected)
        self.assertEqual(levels("confidence", (0.04, 0.0396, 0.0394, 0.02, 0.0194)), expected)
        self.assertEqual(levels("zhang", (0.8, 0.796, 0.794, 0.5, 0.494)), expected)

    def test_show(self):
        self.assertEqual([ui.show(k, v) for k, v in SCORES.items()], ["2.3x", "2.6%", "0.65"])

    def test_every_active_product_has_its_own_script(self):
        for name in ("rules_service_retail.csv", "rules_category_products.csv"):
            d = pd.read_csv(ROOT / "outputs" / name)
            for product in d.loc[d["active_product"].astype(bool), "Recommend"]:
                self.assertIn(product, ui.PRODUCT_SCRIPTS)

    def test_persona_sentence_only_on_the_first_card(self):
        product, persona = "Smooth Balancing Tonic (200ml)", "Machine & Laser Devotees"
        hook = ui.PERSONA_HOOK[persona]
        self.assertIn(hook, ui.product_script(product, persona, True))
        self.assertNotIn(hook, ui.product_script(product, persona, False))
        self.assertEqual(ui.product_script(product, None, True), ui.PRODUCT_SCRIPTS[product])

    def test_unlisted_product_still_gets_a_script(self):
        self.assertGreater(len(ui.product_script("Brand New Thing", None, False)), 20)

    def test_booking_script(self):
        self.assertEqual(ui.booking_script("HIFU Lifting", ["HIFU Lifting"]), "Shall we book your next session before you go?")
        self.assertIn("Eye Treatment", ui.booking_script("Eye Treatment", ["HIFU Lifting"]))


class Cards(unittest.TestCase):
    def card(self, **kw):
        base = dict(title="Toner", price=180.0, script="Say it", scores=SCORES, meanings=MEANINGS, basis="Based on 7 visits")
        return ui.score_card(**{**base, **kw})

    def test_score_card_shows_numbers_levels_and_meanings(self):
        out = self.card(tag=("star", "Suggest this first"))
        for text in ("2.3x", "2.6%", "0.65", "Medium", "lift words", "confidence words", "zhang words",
                     "MYR 180", "Suggest this first", "Based on 7 visits", "Lift", "Confidence", "Zhang score"):
            self.assertIn(text, out)

    def test_text_is_escaped(self):
        self.assertNotIn("<b>x</b>", self.card(title="<b>x</b>"))
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", self.card(title="<b>x</b>"))

    def test_missing_price(self):
        for out in (self.card(price=float("nan")), ui.plain_card("Toner", float("nan"), "Say it")):
            self.assertIn("Ask for the price", out)
            self.assertNotIn("nan", out.lower())
        self.assertNotIn("price", ui.plain_card("HIFU", None, "Say it").lower())

    def test_client_bar(self):
        when = date(2025, 7, 25)
        best = ui.client_bar("Champions", "Machine & Laser Devotees", 25, when)
        for text in ("One of your best clients.", "Machine &amp; Laser Devotees", "Champions", "25 visits", "25 Jul 2025"):
            self.assertIn(text, best)
        self.assertIn("Returning client we had not seen for over a year.", ui.client_bar("At-Risk Regulars", "P", 2, when))
        other = ui.client_bar("New Clients", "P", 1, when)
        self.assertIn("1 visit,", other.replace(" ·", ","))
        self.assertNotIn("best clients", other)
        self.assertNotIn("Returning", other)

    def test_no_emoji_or_inline_svg(self):
        out = self.card() + ui.plain_card("a", 1.0, "b", tag=("heart", "c")) + ui.client_bar("Champions", "P", 1, date(2025, 1, 1)) + ui.page_css()
        self.assertFalse([c for c in out if ord(c) > 0x2B00])
        self.assertNotIn("<svg", out)

    def test_css_respects_reduced_motion(self):
        self.assertIn("prefers-reduced-motion", ui.page_css())



def contrast(a, b):
    def light(colour):
        parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    high, low = sorted((light(a), light(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class LightAndDark(unittest.TestCase):
    TEXT_ON = [("ink", "page"), ("ink", "card"), ("muted", "page"), ("muted", "card"), ("accent", "page"), ("accent", "card"),
               ("ink", "say"), ("accent", "say"), ("good-ink", "good"), ("care-ink", "care"), ("plain-ink", "plain"),
               ("high-ink", "high"), ("medium-ink", "medium"), ("low-ink", "low"), ("on-fill", "fill")]

    def test_text_is_readable_in_both_themes(self):
        for text, background in self.TEXT_ON:
            for mode, name in enumerate(("light", "dark")):
                ratio = contrast(ui.COLOURS[text][mode], ui.COLOURS[background][mode])
                self.assertGreaterEqual(ratio, 4.5, f"{text} on {background} in {name}")

    def test_every_colour_follows_the_theme(self):
        self.assertNotRegex(ui._CSS, r"#[0-9a-fA-F]{3,8}\b|rgba?\(")
        for name in ui.COLOURS:
            self.assertIn(f"var(--ca-{name})", ui._CSS + "var(--ca-page)")

    def test_config_allows_both_themes(self):
        import tomllib
        config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
        self.assertNotIn("base", config["theme"])  # a fixed base would stop it following the browser
        for mode, name in enumerate(("light", "dark")):
            self.assertEqual(config["theme"][name]["backgroundColor"], ui.COLOURS["page"][mode])
            self.assertEqual(config["theme"][name]["textColor"], ui.COLOURS["ink"][mode])
            # Streamlit writes white text on this colour for selected tags
            self.assertGreaterEqual(contrast("#ffffff", config["theme"][name]["primaryColor"]), 4.5, name)


if __name__ == "__main__":
    unittest.main()
