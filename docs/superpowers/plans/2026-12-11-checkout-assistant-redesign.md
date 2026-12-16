# Checkout Assistant Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give front desk staff a one-page Streamlit app with wide, animated product cards, without changing any recommendation.

**Architecture:** `app.py` keeps data loading and `recommend()` and draws the page with normal Streamlit inputs. A new `src/app_ui.py` holds everything that can be tested without Streamlit: code matching, score levels, scripts, and the HTML and CSS for cards. Cards are `<details>` elements shown with `st.html`, animated only with CSS.

**Tech Stack:** Python 3.12, Streamlit 1.68, pandas, `unittest` (pytest is not installed).

**Spec:** `docs/superpowers/specs/2026-12-11-checkout-assistant-redesign-design.md`

## Global Constraints

- `load()` and `recommend()` keep their current behaviour. Nothing in `outputs/`, `data/` or the notebooks changes.
- The text `# UI` must first appear in `app.py` at the page section, and cached functions must use the bare `@st.cache_data` form. `tools/check_recommendations.py` depends on both.
- Levels: Lift 4 / 2, Confidence 4% / 2%, Zhang 0.8 / 0.5, worked out from the rounded number on screen.
- Colours: High `#cdeed8` on `#14532d`, Medium `#fde9b8` on `#6b4700`, Low `#e6e7eb` on `#44464f`, accent `#a3304a`. Every colour has its word and signal bars.
- No emojis. Icons are Arcticons applied as CSS masks, because `st.html` removes inline SVG.
- Card movement takes under 0.5 seconds and is off under `prefers-reduced-motion`.
- All data text is passed through `html.escape`.
- The project is not a git repository, so tasks end with a test run instead of a commit.

## Review Focus

- The code changes from one known client to another without pressing Next client: the old treatments must be cleared. (Task 4)
- Messy codes such as `" cs 00004 "`, `004`, `0`, `CS`, `²` or an emoji: match the right client or show the "can't find" message, never crash. (Task 2)
- A link with an unknown treatment or code: ignore the bad part and still open. (Task 4)
- Several treatments where only some have matching products: show the products, not the "no match" screen. (Task 4)
- A missing price: show "Ask for the price", never "MYR nan". (Task 3)

---

### Task 1: Backup and a baseline for the recommendations

**Files:**
- Create: `archive/app_before_redesign.py` (exact copy of `app.py`)
- Create: `tests/test_recommendations.py`

**Interfaces:**
- Produces: `load_engine(path: Path) -> dict` in the test file. It runs the source before `# UI` with `__file__` set to the project's `app.py` and `st.cache_data` replaced by the identity function, and returns the namespace.

- [ ] **Step 1:** Copy `app.py` to the archive and confirm both files have the same hash.
- [ ] **Step 2:** Write `test_same_recommendations`. For all 29 single treatments and 40 treatment pairs (`random.Random(0)`), with each of the six personas and `"(unknown)"`, assert that old and new `recommend(..., 3)` agree on `Recommend`, `lift`, `confidence`, `zhangs_metric`, `price` and `final_score`, in order.
- [ ] **Step 3:** Run `python -m unittest discover -s tests -v`. Expected: PASS, since both files are still the same.

### Task 2: Plain logic in `src/app_ui.py`

**Files:**
- Create: `src/app_ui.py`
- Test: `tests/test_app_ui.py`

**Interfaces:**
- Produces:
  - `find_code(text: str, codes: Iterable[str]) -> str | None`
  - `level(metric: str, value: float) -> str`, where `metric` is `"lift"`, `"confidence"` or `"zhang"` and the result is `"High"`, `"Medium"` or `"Low"`
  - `show(metric: str, value: float) -> str`, for example `2.3x`, `2.6%`, `0.65`
  - `product_script(product: str, persona: str | None, first: bool) -> str`
  - `booking_script(next_treatment: str, today: list[str]) -> str`

- [ ] **Step 1:** Write the failing tests:

```python
for text in ("4", "004", "cs00004", "CS00004", " cs 00004 "):
    self.assertEqual(find_code(text, CODES), "CS00004")
for text in ("", "0", "CS", "99999", "abc", "²", "🙂"):
    self.assertIsNone(find_code(text, CODES))
self.assertEqual([level("lift", v) for v in (4.0, 3.96, 3.94, 2.0, 1.94)], ["High", "High", "Medium", "Medium", "Low"])
self.assertEqual([level("confidence", v) for v in (0.04, 0.0396, 0.0394, 0.02, 0.0194)], ["High", "High", "Medium", "Medium", "Low"])
self.assertEqual([level("zhang", v) for v in (0.8, 0.796, 0.794, 0.5, 0.494)], ["High", "High", "Medium", "Medium", "Low"])
self.assertEqual((show("lift", 2.3066), show("confidence", 0.026), show("zhang", 0.652)), ("2.3x", "2.6%", "0.65"))
```

  Also assert that every active product in `rules_service_retail.csv` and `rules_category_products.csv` has its own entry in `PRODUCT_SCRIPTS`, that a persona sentence appears only when `first` is true, and that an unlisted product still gets a script.
- [ ] **Step 2:** Run the tests. Expected: FAIL, no module named `app_ui`.
- [ ] **Step 3:** Implement. `PERSONA_HOOK` moves over from `app.py` unchanged. Scripts are one or two sentences about ordinary home care, with no healing or recovery claims.
- [ ] **Step 4:** Run the tests. Expected: PASS.

### Task 3: Icons, styles and card HTML

**Files:**
- Create: `assets/icons/{lotus,say,calendar,star,crown,clock,heart}.svg`, `assets/icons/LICENSE.md`
- Modify: `src/app_ui.py`
- Test: `tests/test_app_ui.py`

**Interfaces:**
- Consumes: `level`, `show` from Task 2
- Produces:
  - `page_css() -> str`, one `<style>` block with the icons embedded
  - `score_card(title, price, script, scores, meanings, basis, tag=None, icon=None) -> str`, where `scores` is `dict[str, float]` keyed `lift`, `confidence`, `zhang`, `meanings` is `dict[str, str]` with the same keys, `tag` is `(icon, text)`, and `price` is `float | None`, with `None` meaning no price line
  - `plain_card(title, price, script, note=None, tag=None, icon=None) -> str`
  - `client_bar(tier: str, persona: str, visits: int, last_visit: date) -> str`

- [ ] **Step 1:** Save the seven icons with scripts, ids and classes removed and `stroke-width` 2.8. Sources, in the order above: `emoji_lotus`, `messages_2`, `simple_calendar`, `favorites`, `emoji_crown`, `emoji_clock_face_three_oclock`, `emoji_heart`. The licence note names Arcticons, links CC BY-SA 4.0 and states the change.
- [ ] **Step 2:** Write failing tests: a score card has all three numbers and level words; `<b>x</b>` in a title comes out escaped; a NaN price shows "Ask for the price" and never "nan"; Champions, At-Risk Regulars and any other tier give the three client bars in the spec; no output has a character above U+2B00 or an `<svg` tag; `page_css()` contains `prefers-reduced-motion`.
- [ ] **Step 3:** Implement the cards to match `full-app-icons.html`. For the movement, the bottom-row scores start shifted up and to the right and transition to their place while the card height grows, with `@starting-style` so it also runs on opening. Clip at the card edge, not at `::details-content`, or the travelling scores are cut off.
- [ ] **Step 4:** Run the tests. Expected: PASS.

### Task 4: The new page

**Files:**
- Modify: `app.py` (script blocks and everything from `# UI` down)
- Create: `.streamlit/config.toml`
- Modify: `requirements.txt` (`streamlit>=1.68`, the version this is tested on)
- Test: `tests/test_page.py` using `streamlit.testing.v1.AppTest`

**Interfaces:**
- Consumes: everything from Tasks 2 and 3
- Produces: widget keys `code`, `persona`, `common`, `more`, `next_client`, and the cached functions `last_day() -> Timestamp` and `popular_product() -> str`

- [ ] **Step 1:** Write failing page tests:
  - Opening the app selects nothing and shows "Choose today's treatment above to see what to suggest."
  - Code `4` with HIFU Lifting shows "Machine & Laser Devotees", "25 visits", "25 Jul 2025" and three product cards, and hides the persona picker.
  - Code `99999` shows "We can't find this code. Check the number, or carry on without it." and the persona picker.
  - Body Slimming Session shows "Do this first", then "You can also mention" with the Doctor Oxygen concentrate.
  - Each of the 29 treatments alone runs without an error and shows at least one card.
  - Body Slimming Session with Picojoie Laser shows products and not "You can also mention".
  - Changing the code from `4` to `27` clears the treatments. Typing a first code keeps them.
  - A link with `code=CS00004&services=Picojoie Laser,Nonsense` selects only Picojoie Laser. Next client then clears every input and the link values.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement the page. Order: title row, inputs, client bar, products, next booking, guide, icon credit. `popular_product()` is the product in the most visits during the 12 months before the last day in the data. Config: `address = "localhost"`, `toolbarMode = "minimal"`, `primaryColor = "#a3304a"`, light theme, usage statistics off.
- [ ] **Step 4:** Run all tests, then `python tools/check_recommendations.py`. Expected: all PASS, and the tool reports the same totals as it does with the archived app.

### Task 5: Check it in a browser and finish

**Files:**
- Modify: `README.md` (icon credit, new files, how to run the tests)

- [ ] **Step 1:** Run the app and compare the three mockup screens at 1280 px wide, then check 768 px for overflow.
- [ ] **Step 2:** Open a card and take measurements part-way. Expected: the height and score positions are between their start and end values. Repeat for closing, and with reduced motion on, where the change is instant.
- [ ] **Step 3:** Open and close a card using only the keyboard.
- [ ] **Step 4:** Update the README, run all tests once more, and stop the mockup viewer and test app.
