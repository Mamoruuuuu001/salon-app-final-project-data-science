"""Uses the app the way staff do, without a browser."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
START = "Choose today's treatment above to see what to suggest."
UNKNOWN = "We can't find this code. Check the number, or carry on without it."


def open_app(**link):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    for key, value in link.items():
        at.query_params[key] = value
    return at.run()


def shown(at):
    from html import unescape
    return unescape(" ".join(e.proto.body for e in at.get("html") if "<style>" not in e.proto.body))


def common_options(at):
    return [o.content for o in at.button_group(key="common").proto.options]


def choose(at, *treatments):
    common = [t for t in treatments if t in common_options(at)]
    at.button_group(key="common").set_value(common)
    at.multiselect(key="more").set_value([t for t in treatments if t not in common])
    return at.run()


def chosen(at):
    return list(at.session_state["common"] or []) + list(at.session_state["more"] or [])


class Page(unittest.TestCase):
    def ok(self, at):
        self.assertFalse(at.exception, at.exception)
        return at

    def has_persona_picker(self, at):
        return any(s.key == "persona" for s in at.selectbox)

    def test_opens_with_nothing_selected(self):
        at = self.ok(open_app())
        self.assertEqual(chosen(at), [])
        self.assertIn(START, shown(at))
        self.assertTrue(self.has_persona_picker(at))
        self.assertNotIn("ca-card", shown(at))

    def test_known_client_with_matching_products(self):
        at = open_app()
        at.text_input(key="code").set_value("4").run()
        html = shown(self.ok(choose(at, "HIFU Lifting")))
        for text in ("Machine & Laser Devotees", "25 visits", "25 Jul 2025", "Book their next visit", "Laser & Light Therapy"):
            self.assertIn(text, html)
        self.assertEqual(html.split("Book their next visit</h2>")[0].count("<details"), 3)
        self.assertEqual(html.count("Suggest this first"), 1)
        self.assertFalse(self.has_persona_picker(at))

    def test_unknown_code(self):
        at = open_app()
        at.text_input(key="code").set_value("99999").run()
        self.ok(at)
        self.assertIn(UNKNOWN, " ".join(w.value for w in at.warning))
        self.assertTrue(self.has_persona_picker(at))

    def test_no_matching_product(self):
        html = shown(self.ok(choose(open_app(), "Body Slimming Session")))
        self.assertIn("Do this first", html)
        self.assertIn("Shall we book your next session before you go?", html)
        self.assertLess(html.index("Do this first"), html.index("You can also mention"))
        self.assertIn("Doctor Oxygen", html.split("You can also mention")[1])

    def test_every_treatment_gives_staff_something_to_do(self):
        at = open_app()
        treatments = common_options(at) + list(at.multiselect(key="more").options)
        self.assertEqual(len(treatments), 29)
        for treatment in treatments:
            with self.subTest(treatment):
                html = shown(self.ok(choose(at, treatment)))
                self.assertIn("ca-card", html)
                self.assertNotIn("nan", html.lower().split())

    def test_mixed_treatments_show_the_products(self):
        html = shown(self.ok(choose(open_app(), "Body Slimming Session", "Picojoie Laser")))
        self.assertIn("Suggest this first", html)
        self.assertNotIn("You can also mention", html)

    def test_changing_client_clears_treatments(self):
        at = choose(open_app(), "HIFU Lifting", "Eye Treatment")
        at.text_input(key="code").set_value("4").run()
        self.assertEqual(chosen(at), ["HIFU Lifting", "Eye Treatment"])
        at.text_input(key="code").set_value("CS00004").run()
        self.assertEqual(chosen(at), ["HIFU Lifting", "Eye Treatment"])
        at.text_input(key="code").set_value("27").run()
        self.assertEqual(chosen(self.ok(at)), [])
        self.assertIn(START, shown(at))

    def test_treatment_clicked_right_after_a_new_code_is_kept(self):
        at = open_app()
        at.text_input(key="code").set_value("27").run()
        choose(at, "Body Slimming Session")
        at.text_input(key="code").set_value("4")
        choose(at, "Body Slimming Session", "HIFU Lifting")
        self.assertEqual(chosen(self.ok(at)), ["HIFU Lifting"])

    def test_link_then_next_client(self):
        at = self.ok(open_app(code="CS00004", services="Picojoie Laser,Nonsense"))
        self.assertEqual(chosen(at), ["Picojoie Laser"])
        self.assertIn("Machine & Laser Devotees", shown(at))
        at.button(key="next_client").click().run()
        self.ok(at)
        self.assertEqual((chosen(at), at.text_input(key="code").value), ([], ""))
        self.assertIn(START, shown(at))
        self.assertNotIn("code", at.query_params)
        self.assertIn(START, shown(at.run()))


if __name__ == "__main__":
    unittest.main()
