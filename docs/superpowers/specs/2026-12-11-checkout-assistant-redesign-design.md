# Checkout Assistant redesign

Date: 2026-12-11. Status: approved by the user on 2026-12-11.

Items marked **(proposed)** were filled in by Claude. Everything else was decided in conversation.

## Why

`app.py` is used by front desk staff who are not comfortable with technology. Today it shows statistics before the product script, uses data science words, opens with a treatment already selected, and has no useful answer for 15 of the 29 treatments. It is also a Data Science final project, so Lift, Confidence and Zhang must always be visible.

## Goals

- Staff choose a treatment and can read out a suggestion without scrolling past statistics.
- Every treatment gives staff something to do and say.
- Lift, Confidence and the Zhang score are visible on every matched product card.

## Not changing

- The recommendation method, its ranking, the notebooks and the files in `outputs/`.
- How the app is started: `streamlit run app.py`. Links such as `?code=CS00004&services=Picojoie Laser` keep working.

## What would make this a failure

- Staff read advice for the wrong client or treatment.
- A label makes a weak result sound strong.
- The scores shown differ from the ones the current app calculates.

## Approaches considered

1. **Standard Streamlit pieces only.** Least code, but no smooth change between the two card versions.
2. **Streamlit inputs with custom HTML and CSS cards. Chosen.** Can match the approved mockup and stays one Python app. Cost: some CSS to maintain.
3. **A separate website.** Most control, but discards the submitted Streamlit app.

The user handed over this choice. Claude picked option 2.

## The screen

One page, no sidebar. The approved mockup is `.superpowers/brainstorm/1408-1796977079/content/full-app-icons.html`.

### Top area

- Title "Checkout Assistant" and a **Next client** button that clears every input, including values that came from a link.
- **Customer code (optional).** Accepts `CS00004`, `cs00004` or `4`. Changing from one known client to another clears the old treatments but keeps any clicked just now. An unknown code shows: "We can't find this code. Check the number, or carry on without it." **(proposed wording)**
- **Client persona (optional).** Shown only when there is no recognised code. Default "Not sure". With a recognised code the persona is filled in automatically.
- **What treatment did they have today?** Buttons for the six most common treatments, and "More treatments" for the other 23. Several can be selected. Nothing is selected at the start.
- With no treatment selected, the page shows: "Choose today's treatment above to see what to suggest."

### Client bar

Shown when the code is recognised. It always has the persona, the value group (for example Champions), the number of visits and the last visit as a date.

| Value group | Colour | Message |
|---|---|---|
| Champions | Green | One of your best clients. Thank them and mention the loyalty perks. |
| At-Risk Regulars | Amber | Returning client we had not seen for over a year. Offer the win-back voucher and book their next visit before they leave. |
| All others | Grey | No message, details only **(proposed)** |

The last visit date is worked out from the last day in the data (15 Nov 2025), not from today.

### Product cards

Up to three wide cards, stacked. The "How many suggestions" slider is removed.

- **Closed:** product and price on the left, script in the middle, three scores on the right.
- **Open:** clicking the card smoothly moves the scores to a row underneath, each with a plain explanation, plus the number of past visits behind the suggestion. Clicking again closes it the same way. **The opening animation is a requirement, not a nice-to-have:** the card grows smoothly, the scores visibly travel from the right side to the bottom row, and the explanations fade in, all in under half a second. It also works from the keyboard, and the movement is switched off for people who turn off animations.
- The first card is marked "Suggest this first".
- A missing price shows "Ask for the price". **(proposed wording)**

### Score levels

| | High (green) | Medium (amber) | Low (grey) |
|---|---|---|---|
| Lift | 4x or more | 2x to under 4x | under 2x |
| Confidence | 4% or more | 2% to under 4% | under 2% |
| Zhang score | 0.8 or more | 0.5 to under 0.8 | under 0.5 |

- Every colour comes with its word and small signal bars.
- Levels use the rounded number on screen, so staff never see "4.0%" marked Medium. **(proposed)**
- The guide at the bottom says that High means high compared with the app's other suggestions. The highest confidence for any single treatment is 8.2%.

### Scripts

- Each product gets one or two short sentences of its own, instead of the same opening and ending on every card.
- The first card also gets the existing persona sentence when the persona is known. This keeps the persona-tailored script described in the report. **(proposed)**
- Scripts describe ordinary home care and make no medical claims. **(proposed)**

### Next booking

- When a treatment has a matching next treatment in the data, up to two cards appear under "Book their next visit", in the same design with the same scores.
- When products exist but no matching next treatment does, this section is left out, as it is today.

### No matching product

1. The booking section comes first, marked "Do this first". It shows the matching next treatment if there is one, otherwise a simple prompt to rebook today's treatment.
2. Below it, "You can also mention" shows one popular product: the active product bought in the most visits during the last 12 months of data. It is currently Doctor Oxygen Skin Repair Concentrate, with 43 visits.
3. The popular product card has no scores and says why: it is not matched to the treatment.

### Guide at the bottom

A closed section, "How these suggestions work", keeps the technical explanation for grading: the significance test, the 95% floor, the 80/20 check and the discontinued product filter.

## Light and dark

Added on request after the build. The app follows the browser's theme. Anyone can choose System, Light or Dark in the menu at the
top right, and that browser remembers the choice. All text has a contrast of at least 4.5 to 1 in both themes.

## Icons

- Arcticons replace all emojis: lotus (title), speech bubble (Say this), calendar (booking), star (first suggestion), crown (best clients), clock (returning client), heart (popular).
- The SVG files are stored in `assets/icons/`, so the app works without internet.
- Streamlit removes SVG drawings placed directly in the page, so icons are applied through CSS masks. This was tested in Streamlit 1.68.
- Arcticons are licensed CC BY-SA 4.0. The app and `README.md` credit Arcticons, link to the licence and say the line thickness was changed.

## Files

| File | Change |
|---|---|
| `app.py` | New page. The data loading and `recommend()` stay as they are. The `# UI` marker stays, because `tools/check_recommendations.py` relies on it. |
| `src/app_ui.py` | New. Card HTML, styles, icons, score levels, scripts and customer code matching. |
| `assets/icons/` | New. Seven icons and a licence note. |
| `archive/app_before_redesign.py` | New. A copy of the current app, because the project has no version history. |
| `.streamlit/config.toml` | New. Sets the colours, hides the "Deploy" button, and makes the app reachable only from the computer it runs on. **(proposed)** |
| `requirements.txt` | Raise the minimum Streamlit version to one that has treatment buttons. |
| `README.md` | Add the icon credit. |
| `tests/` | New. The checks below. |

Text from the data is escaped before it goes into a card.

## Checks before it is called done

- For every treatment and persona, the products, order and scores match the current app.
- Score levels are right at each cut-off.
- `4`, `cs00004` and `CS00004` find the same client. Unknown codes show the message.
- Next client clears everything, including after opening a link.
- All 29 treatments show at least one thing to do.
- Every product the app can suggest has a suitable script.
- Opening and closing a card is visibly animated in the running app, checked part-way through the movement.
- The three mockup screens are compared with the running app in a browser.

## Left for later

- Figure 4 in the report shows the old app and needs a new annotated screenshot.
