"""Words, score levels and card design for the Checkout Assistant (app.py).

Nothing here touches the recommendation method. Streamlit is not imported, so
everything in this file can be tested on its own.
"""
from __future__ import annotations

import base64
import math
from html import escape
from pathlib import Path

ICONS = Path(__file__).resolve().parents[1] / "assets" / "icons"


# ----------------------------------------------------------------------------
# Customer code
# ----------------------------------------------------------------------------
def find_code(text, codes):
    """Match what staff typed ("CS00004", "cs00004" or just "4") to a real code."""
    typed = "".join(str(text).split()).upper()
    if typed.isascii() and typed.isdigit():
        typed = f"CS{int(typed):05d}"
    return typed if typed in set(codes) else None


# ----------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------
LABELS = {"lift": "Lift", "confidence": "Confidence", "zhang": "Zhang score"}
CUT_OFFS = {"lift": (4.0, 2.0), "confidence": (4.0, 2.0), "zhang": (0.8, 0.5)}  # (High from, Medium from)


def _on_screen(metric, value):
    """The number as staff see it, so a level never disagrees with its number."""
    if metric == "confidence":
        return round(value * 100, 1)
    return round(value, 1 if metric == "lift" else 2)


def show(metric, value):
    number = _on_screen(metric, value)
    return {"lift": f"{number:.1f}x", "confidence": f"{number:.1f}%", "zhang": f"{number:.2f}"}[metric]


def level(metric, value):
    high, medium = CUT_OFFS[metric]
    number = _on_screen(metric, value)
    return "High" if number >= high else "Medium" if number >= medium else "Low"


# ----------------------------------------------------------------------------
# What staff can say
# ----------------------------------------------------------------------------
PRODUCT_SCRIPTS = {
    "24 Hours Hydro Matte Gel (30ml)": "This light gel keeps your skin hydrated through the day without feeling oily.",
    "6 Action Concentrate (30ml)": "This concentrate is an easy extra step to look after your skin at home.",
    "Alpine Refreshing Toner (200ml)": "This toner freshens your skin and prepares it for your serum.",
    "Amazing Luminance - Holistic Oxygenating Cellular Cream (50g)": "This cream is a lovely last step at home to keep your skin soft after today.",
    "Anti-Fatigue Eye Contour Gel (15g)": "This eye gel is a simple way to keep caring for your eye area every day.",
    "Deep Cleansing Cleanser (200ml)": "This cleanser keeps your skin clean and fresh until your next treatment.",
    "Dermazulen Soothing Lotion (200ml)": "This is a gentle, soothing lotion to use at home after your treatment.",
    "Doctor Defendo - Phenomenal Skin Protect Cream (50g)": "This cream helps protect your skin from dryness every day.",
    "Doctor Oxygen - Extraordinary Skin Repair Concentrate (30ml)": "Your skin could use some extra care after today. This repair concentrate is an easy way to do that at home.",
    "Future Oxygen - Foaming Aqueous Skin Concentrate (50ml)": "This light foaming concentrate is an easy way to keep your skin fresh at home.",
    "P-Skin Hydrating Hyaluronic Acid Ampoule": "This ampoule gives your skin an extra boost of hydration after today.",
    "Purifying Lotion (200ml)": "This lotion keeps your skin feeling clean and fresh between visits.",
    "Shield Nude - Holistic Solar Defence Fluid SPF30 + EPF (50ml)": "Sun protection matters most after a treatment. This one is light enough for every day.",
    "Skin Defining Peptides Ampoule ( 1.5ml/btlx10btls)": "These ampoules are small single steps you can add to your routine at home.",
    "Skin Refining Bakuchiol Ampoule ( 1.5ml/btl x 10 btls)": "These ampoules help your skin feel smoother, and they are easy to use at home.",
    "Smart Tone - Color Control Correction Cream SPF30 (50ml)": "Sun protection matters most after a treatment. This cream evens out your skin tone too.",
    "Smooth Balancing Tonic (200ml)": "This toner locks in hydration and prepares your skin for your serum.",
    "Stress Manager - Swiss Rejuvenating Oil (30ml)": "A few drops of this oil at home help you keep that relaxed feeling from today.",
    "Super Oxygen - Skin Fitness Mask (50g)": "Use this mask once a week to keep that fresh glow between visits.",
}
ANY_PRODUCT_SCRIPT = "This is an easy way to keep looking after yourself at home after today."
POPULAR_SCRIPT = "This is one of our clients' favourites for home care. Would you like to try it?"

PERSONA_HOOK = {
    "Machine & Laser Devotees": "To protect your investment in machine treatments, home care makes every session last longer.",
    "Classic Facial Loyalists": "It's the same line we used on you today, so your skin already knows it.",
    "Body Slimming Package Regulars": "Many of our slimming members add this as a simple first step into home care.",
    "TCM Wellness Seekers": "It fits nicely into a gentle, holistic routine at home.",
    "Promo-Driven Bargain Seekers": "We can check today's member promotion or a bundle price for you.",
    "Retail-Only Product Shoppers": "It pairs well with the products you already use from us.",
}


def product_script(product, persona, first):
    """Only the first card carries the persona sentence, so cards don't repeat each other."""
    script = PRODUCT_SCRIPTS.get(product, ANY_PRODUCT_SCRIPT)
    hook = PERSONA_HOOK.get(persona) if first else None
    return f"{script} {hook}" if hook else script


def booking_script(next_treatment, today):
    if next_treatment in today:
        return "Shall we book your next session before you go?"
    return f"{next_treatment} goes well with what you had today. Shall we book that for your next visit?"


# ----------------------------------------------------------------------------
# Cards
# ----------------------------------------------------------------------------
def _icon(name):
    return f'<span class="ca-ic ca-ic-{name}" aria-hidden="true"></span>'


def _pill(word):
    return (f'<span class="ca-pill ca-{word.lower()}"><span class="ca-bars" aria-hidden="true">'
            f'<b></b><b></b><b></b></span>{word}</span>')


def _product(title, price, tag, icon):
    out = f'<div class="ca-name">{_icon(icon) if icon else ""}{escape(title)}</div>'
    if price is not None:
        out += f'<div class="ca-price">{"Ask for the price" if math.isnan(price) else f"MYR {price:,.0f}"}</div>'
    if tag:
        out += f'<div class="ca-tag">{_icon(tag[0])}{escape(tag[1])}</div>'
    return f"<div>{out}</div>"


def _say(script):
    return f'<div class="ca-say"><div class="ca-say-label">{_icon("say")}Say this</div><div class="ca-words">“{escape(script)}”</div></div>'


def score_card(title, price, script, scores, meanings, basis, tag=None, icon=None):
    """A card that opens on click: scores move from the right side to a row with explanations."""
    side = "".join(f'<div class="ca-row"><span>{LABELS[k]}</span><strong>{show(k, v)}</strong>{_pill(level(k, v))}</div>'
                   for k, v in scores.items())
    row = "".join(f'<div class="ca-score"><div class="ca-move"><div class="ca-muted">{LABELS[k]}</div>'
                  f'<div class="ca-value"><strong>{show(k, v)}</strong>{_pill(level(k, v))}</div></div>'
                  f'<div class="ca-meaning">{escape(meanings[k])}</div></div>' for k, v in scores.items())
    return (f'<details class="ca-card ca-open"><summary>{_product(title, price, tag, icon)}'
            f'<div>{_say(script)}<div class="ca-hint"><span class="ca-more">What do these numbers mean?</span>'
            f'<span class="ca-less">Close</span></div></div><div class="ca-side">{side}</div></summary>'
            f'<div class="ca-grow"><div class="ca-inner"><div class="ca-scores">{row}</div>'
            f'<div class="ca-basis">{escape(basis)}</div></div></div></details>')


def plain_card(title, price, script, note=None, tag=None, icon=None):
    note = f'<div class="ca-note">{escape(note)}</div>' if note else ""
    return f'<div class="ca-card ca-plain">{_product(title, price, tag, icon)}<div>{_say(script)}{note}</div></div>'


def client_bar(tier, persona, visits, last_visit):
    tone, message = {
        "Champions": ("good", f"{_icon('crown')}<strong>One of your best clients.</strong> "
                              "Thank them and mention the loyalty perks."),
        "At-Risk Regulars": ("care", f"{_icon('clock')}<strong>Returning client we had not seen for over a year.</strong> "
                                     "Offer the win-back voucher and book their next visit before they leave."),
    }.get(tier, ("plain", ""))
    details = (f"Persona: <strong>{escape(persona)}</strong> · {escape(tier)} · {visits} visit{'' if visits == 1 else 's'}"
               f" · last visit {last_visit.day} {last_visit:%b %Y}")
    return f'<div class="ca-bar ca-bar-{tone}">{f"<div>{message}</div>" if message else ""}<div>{details}</div></div>'


def empty_state(text):
    return f'<div class="ca-empty">{escape(text)}</div>'


def heading(text):
    return f'<h2 class="ca-heading">{escape(text)}</h2>'


def page_title(text):
    return f'<h1 class="ca-title">{_icon("lotus")}{escape(text)}</h1>'


# name: (light, dark). Streamlit marks the page as light or dark, and light-dark() in CSS follows it straight away.
COLOURS = {
    "page": ("#ffffff", "#17161a"), "card": ("#ffffff", "#201e24"), "line": ("#d5d5dc", "#45424c"),
    "ink": ("#2b2b33", "#f0eef2"), "muted": ("#55555f", "#b8b4be"),
    "accent": ("#a3304a", "#f2a3b5"), "fill": ("#a3304a", "#a3304a"), "on-fill": ("#ffffff", "#ffffff"),
    "say": ("#faf4f5", "#30252a"), "shadow": ("#50142318", "#00000066"),
    "good": ("#eaf6ee", "#17321f"), "good-ink": ("#174f31", "#bde8cb"),
    "care": ("#fff3d6", "#3b2d0d"), "care-ink": ("#5c3d00", "#f8dd9c"),
    "plain": ("#f1f1f4", "#2a282f"), "plain-ink": ("#3a3a44", "#d8d5de"),
    "high": ("#cdeed8", "#1e5033"), "high-ink": ("#14532d", "#cdf4da"),
    "medium": ("#fde9b8", "#5c4409"), "medium-ink": ("#6b4700", "#fee6a8"),
    "low": ("#e6e7eb", "#3f3d46"), "low-ink": ("#44464f", "#dfdde5"),
}


def page_css():
    # Streamlit removes <svg> tags, so each icon is a CSS mask filled with the text colour.
    icons = "".join(
        f'.ca-ic-{p.stem}{{--i:url("data:image/svg+xml;base64,{base64.b64encode(p.read_bytes()).decode()}")}}'
        for p in sorted(ICONS.glob("*.svg")))
    colours = "".join(f"--ca-{name}:light-dark({light},{dark});" for name, (light, dark) in COLOURS.items())
    return f"<style>.stApp{{{colours}}}{icons}{_CSS}</style>"


_CSS = """
.ca-ic{display:inline-block;width:1.35em;height:1.35em;margin-right:.4em;vertical-align:-.3em;background:currentColor;
  -webkit-mask:var(--i) center/contain no-repeat;mask:var(--i) center/contain no-repeat}
h1.ca-title{font-size:1.7rem;font-weight:700;margin:0;padding:0;color:var(--ca-ink)}
.ca-title .ca-ic{color:var(--ca-accent)}
h2.ca-heading{font-size:1.2rem;font-weight:700;margin:.4rem 0 0;padding:0;color:var(--ca-ink)}
.ca-empty{border:2px dashed var(--ca-line);border-radius:12px;padding:2.2rem 1rem;text-align:center;color:var(--ca-muted);font-size:1.1rem}
.ca-bar{border-radius:8px;padding:.8rem 1rem;line-height:1.6}
.ca-bar-good{background:var(--ca-good);color:var(--ca-good-ink)}
.ca-bar-care{background:var(--ca-care);color:var(--ca-care-ink)}
.ca-bar-plain{background:var(--ca-plain);color:var(--ca-plain-ink)}

.ca-card{border:1px solid var(--ca-line);border-radius:12px;background:var(--ca-card);color:var(--ca-ink);margin-bottom:.75rem}
.ca-card summary,.ca-plain{display:grid;column-gap:1.4rem;row-gap:1rem;padding:1.1rem 1.25rem}
.ca-plain{grid-template-columns:minmax(0,3.2fr) minmax(0,7.7fr)}
.ca-name{font-weight:700;font-size:1.08rem;line-height:1.3}
.ca-price{font-size:1.2rem;font-weight:700;margin-top:.35rem}
.ca-tag{margin-top:.35rem;font-weight:600;font-size:.95rem;color:var(--ca-accent)}
.ca-say{background:var(--ca-say);color:var(--ca-ink);border-radius:8px;padding:.75rem 1rem;font-size:1.08rem;line-height:1.5}
.ca-say-label{font-size:.9rem;font-weight:700;color:var(--ca-accent);margin-bottom:.15rem}
.ca-note,.ca-hint,.ca-basis,.ca-muted{color:var(--ca-muted)}
.ca-note,.ca-hint{font-size:.92rem;margin-top:.6rem}

.ca-row{display:grid;grid-template-columns:1fr auto 6.6rem;gap:.6rem;align-items:center;padding:.25rem 0;white-space:nowrap}
.ca-row>span:first-child{color:var(--ca-muted)}
.ca-row strong{font-size:1.1rem}
.ca-pill{display:inline-flex;align-items:center;gap:.45rem;width:max-content;border-radius:999px;padding:.2rem .7rem;
  font-size:.9rem;font-weight:600}
.ca-bars{display:inline-flex;align-items:flex-end;gap:2px;height:11px}
.ca-bars b{width:3px;background:currentColor;opacity:.25}
.ca-bars b:nth-child(1){height:5px}.ca-bars b:nth-child(2){height:8px}.ca-bars b:nth-child(3){height:11px}
.ca-high .ca-bars b,.ca-medium .ca-bars b:nth-child(-n+2),.ca-low .ca-bars b:nth-child(1){opacity:1}
.ca-high{background:var(--ca-high);color:var(--ca-high-ink)}
.ca-medium{background:var(--ca-medium);color:var(--ca-medium-ink)}
.ca-low{background:var(--ca-low);color:var(--ca-low-ink)}

/* The card that opens. It clips at its own edge, so scores can travel across the inside while it grows. */
.ca-open{container-type:inline-size;overflow:hidden;transition:border-color .2s,box-shadow .2s}
.ca-open:hover,.ca-open[open]{border-color:var(--ca-accent)}
.ca-open[open]{box-shadow:0 4px 16px var(--ca-shadow)}
.ca-open summary{list-style:none;cursor:pointer;border-radius:12px;
  grid-template-columns:minmax(0,3.2fr) minmax(0,4.7fr) minmax(0,3fr);
  transition:grid-template-columns .42s cubic-bezier(.2,.8,.2,1),column-gap .42s}
.ca-open summary::-webkit-details-marker{display:none}
.ca-open summary:focus-visible{outline:3px solid var(--ca-accent);outline-offset:-3px}
.ca-open[open] summary{grid-template-columns:minmax(0,3.2fr) minmax(0,7.7fr) minmax(0,0fr);column-gap:1.4rem}
/* Same line breaks open and closed, so the height never jumps while the box widens */
.ca-open .ca-words{max-width:calc((100cqw - 5.3rem)*4.7/10.9 - 2rem)}
.ca-side{min-width:0;overflow:hidden;transition:opacity .2s .2s}
.ca-open[open] .ca-side{opacity:0;visibility:hidden;transition:opacity .08s}
.ca-hint span::before{content:"";display:inline-block;width:.45em;height:.45em;margin:0 .6em .12em .2em;
  border:solid currentColor;border-width:0 2px 2px 0;transform:rotate(-45deg)}
.ca-hint .ca-less::before{transform:rotate(45deg);margin-bottom:.22em}
.ca-less,.ca-open[open] .ca-more{display:none}
.ca-open[open] .ca-less{display:inline}
/* Growing a grid row from 0fr to 1fr animates the height in every browser; Firefox can't animate to height:auto */
.ca-open::details-content{content-visibility:visible}
.ca-grow{display:grid;grid-template-rows:0fr;transition:grid-template-rows .42s cubic-bezier(.2,.8,.2,1)}
/* "visibility" hides closed content from the keyboard and screen readers, but only after the closing movement ends */
.ca-inner{min-height:0;visibility:hidden;transition:visibility .42s}
.ca-open[open] .ca-grow{grid-template-rows:1fr}
.ca-open[open] .ca-inner{visibility:visible}
.ca-scores{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.4rem;margin:0 1.25rem;padding:.9rem 0 .4rem;
  border-top:1px solid var(--ca-line)}
.ca-value{display:flex;align-items:center;gap:.65rem;margin:.1rem 0 .25rem}
.ca-value strong{font-size:1.3rem}
.ca-meaning{font-size:.95rem;line-height:1.4;color:var(--ca-muted)}
.ca-basis{font-size:.92rem;margin:0 1.25rem;padding:.35rem 0 1rem}
.ca-score:nth-child(1){--x:210%;--y:-8.2rem}
.ca-score:nth-child(2){--x:104%;--y:-6.2rem}
.ca-score:nth-child(3){--x:0%;--y:-4.2rem}
.ca-move{translate:var(--x) 0;transform:translateY(var(--y));opacity:0;
  transition:translate .44s cubic-bezier(.45,.05,.2,1),transform .26s cubic-bezier(.2,.8,.2,1),opacity .18s}
.ca-meaning,.ca-basis{opacity:0;transition:opacity .2s}
.ca-open[open] .ca-move{translate:0 0;transform:none;opacity:1}
.ca-open[open] .ca-meaning,.ca-open[open] .ca-basis{opacity:1;transition:opacity .24s .2s}
@media (max-width:900px){
  .ca-open summary,.ca-open[open] summary,.ca-plain{grid-template-columns:minmax(0,1fr)}
  .ca-open .ca-words{max-width:none}
  .ca-open[open] .ca-side{display:none}
  .ca-row{grid-template-columns:8rem 4rem 1fr}
  .ca-score{--x:0%!important;--y:-3rem!important}
}
@media (max-width:560px){.ca-scores{grid-template-columns:minmax(0,1fr)}}
@media (prefers-reduced-motion:reduce){
  .ca-open,.ca-open *,.ca-open::details-content{transition:none!important}
}

.ca-credit,.ca-credit a{color:var(--ca-muted);font-size:.85rem}

/* Streamlit's own parts */
.block-container{max-width:1180px;padding-top:4.4rem}
[data-testid="stWidgetLabel"] p{font-size:1rem;font-weight:600}
.st-key-next_client button{border-color:var(--ca-accent);color:var(--ca-accent);min-height:2.8rem}
.st-key-next_client button p{font-size:1rem;font-weight:600}
.st-key-common button{min-height:2.8rem;padding:.4rem 1.05rem}
.st-key-common button p{font-size:1rem}
.st-key-common button[aria-pressed="true"]{background:var(--ca-fill)!important;border-color:var(--ca-fill)!important}
.st-key-common button[aria-pressed="true"] p{color:var(--ca-on-fill)!important;font-weight:600}
"""
