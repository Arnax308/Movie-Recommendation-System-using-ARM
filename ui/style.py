"""Visual layer: global CSS plus small HTML building blocks (page banner, cards, callouts).

Everything here is presentation only. Colours follow the same fixed per-entity order as the charts.
"""
from html import escape

import streamlit as st

INK = "#1d1c1a"
INK_2 = "#52514e"
INK_3 = "#7a7974"
LINE = "#e4e2dd"

# Status colours: reserved for verdicts (never reused as a series colour), always shown with icon + text.
STATUS = {"good": ("#0f7a52", "#e8f6ef", "check_circle"),
          "warning": ("#946200", "#fdf4dc", "error"),
          "critical": ("#b3261e", "#fdecea", "cancel")}

CSS = """
<style>
/* ---------- page frame ---------- */
.block-container {padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1320px;}
h1, h2, h3 {letter-spacing: -0.015em;}
[data-testid="stCaptionContainer"] {color: #6f6e69;}
hr {margin: 1.4rem 0 !important;}

/* ---------- metrics as cards ---------- */
[data-testid="stMetric"] {
  background: #ffffff; border: 1px solid #e4e2dd; border-radius: 14px;
  padding: 14px 18px 12px; box-shadow: 0 1px 2px rgba(20, 18, 14, .04);
}
[data-testid="stMetricLabel"] p {
  font-size: .74rem !important; font-weight: 650; letter-spacing: .06em;
  text-transform: uppercase; color: #7a7974;
}
[data-testid="stMetricValue"] {color: #1d1c1a;}

/* ---------- forms as raised cards ---------- */
[data-testid="stForm"] {background: #ffffff; box-shadow: 0 1px 3px rgba(20, 18, 14, .05);}

/* ---------- tabs as a segmented control (react-aria tabs) ---------- */
.stTabs [role="tablist"] {
  gap: 4px; background: #efeee9; padding: 4px; border-radius: 12px; width: fit-content;
  max-width: 100%; overflow-x: auto; border: none;
}
.stTabs [role="tablist"]::before, .stTabs [role="tablist"]::after,
.stTabs [data-testid="stTab"]::before, .stTabs [data-testid="stTab"]::after {display: none !important;}
.stTabs [data-testid="stTab"] {
  height: 34px; padding: 0 16px; border-radius: 9px; background: transparent; border: none !important;
  color: #5d5c58; display: flex; align-items: center; margin: 0 !important;
}
.stTabs [data-testid="stTab"] p {font-weight: 600; font-size: .92rem;}
.stTabs [data-testid="stTab"][data-selected="true"] {
  background: #ffffff; color: #1d1c1a; box-shadow: 0 1px 3px rgba(20, 18, 14, .14);
}
.stTabs [role="tabpanel"] {padding-top: 1.1rem;}

/* ---------- expanders, dataframes ---------- */
[data-testid="stExpander"] details {background: #ffffff; border-radius: 12px;}
[data-testid="stDataFrame"] {border-radius: 12px; overflow: hidden;}

/* ---------- sidebar ---------- */
[data-testid="stSidebarNav"] a {border-radius: 10px; margin: 1px 0;}
[data-testid="stSidebarNav"] a[aria-current="page"] {background: #ffffff; box-shadow: 0 1px 2px rgba(20,18,14,.08);}
[data-testid="stSidebarNav"] a[aria-current="page"] span {font-weight: 650; color: #1d1c1a;}

/* ---------- custom blocks ---------- */
.material-symbols-rounded {
  font-family: "Material Symbols Rounded"; font-weight: normal; font-style: normal; font-size: 20px;
  line-height: 1; letter-spacing: normal; text-transform: none; display: inline-block; white-space: nowrap;
  font-feature-settings: "liga"; -webkit-font-smoothing: antialiased;
}
.lab-hero {
  position: relative; overflow: hidden; border: 1px solid #e4e2dd; border-radius: 18px;
  padding: 28px 32px 24px; margin-bottom: 6px;
  background:
    radial-gradient(circle at 1px 1px, color-mix(in srgb, var(--accent) 22%, transparent) 1px, transparent 0) 0 0 / 18px 18px,
    linear-gradient(120deg, #ffffff 35%, color-mix(in srgb, var(--accent) 10%, #ffffff) 100%);
}
.lab-hero::after {
  content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; border-radius: 50%;
  background: radial-gradient(circle, color-mix(in srgb, var(--accent) 22%, transparent), transparent 70%);
}
.lab-hero > * {position: relative; z-index: 1;}
.lab-eyebrow {
  display: inline-flex; align-items: center; gap: 8px; font-size: .74rem; font-weight: 700;
  letter-spacing: .09em; text-transform: uppercase; color: var(--accent);
}
.lab-eyebrow i {width: 8px; height: 8px; border-radius: 50%; background: var(--accent); display: inline-block;}
.lab-title {font-size: 2.15rem; line-height: 1.15; font-weight: 750; letter-spacing: -0.025em; color: #1d1c1a; margin: 8px 0 8px;}
.lab-sub {font-size: 1.02rem; line-height: 1.55; color: #52514e; max-width: 820px; margin: 0;}
.lab-chips {display: flex; flex-wrap: wrap; gap: 6px; margin-top: 16px;}
.lab-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px;
  background: rgba(255,255,255,.85); border: 1px solid #e4e2dd; font-size: .8rem; color: #3d3c39; font-weight: 550;
}
.lab-chip b {font-weight: 700; color: #1d1c1a;}
.lab-chip i {width: 8px; height: 8px; border-radius: 50%; display: inline-block;}

.lab-section {display: flex; align-items: baseline; gap: 12px; margin: 1.6rem 0 .5rem;}
.lab-section h3 {font-size: 1.28rem; font-weight: 650; margin: 0; padding: 0; color: #1d1c1a;}
.lab-section span {font-size: .9rem; color: #7a7974;}
.lab-section::before {content: ""; width: 4px; align-self: stretch; border-radius: 4px; background: var(--accent, #2a78d6);}

.lab-grid {display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));}
.lab-card {
  background: #ffffff; border: 1px solid #e4e2dd; border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(20,18,14,.04); border-top: 4px solid var(--accent, #e4e2dd);
  display: flex; flex-direction: column; gap: 6px; min-width: 0;
}
.lab-card-head {display: flex; align-items: center; justify-content: space-between; gap: 8px;}
.lab-card h4 {margin: 0; padding: 0; font-size: 1.05rem; font-weight: 700; color: #1d1c1a;}
.lab-tag {
  font-size: .7rem; font-weight: 700; letter-spacing: .05em; text-transform: uppercase; white-space: nowrap;
  padding: 3px 8px; border-radius: 6px; color: #3d3c39; background: #f1f0ec;
}
.lab-card p {margin: 0; font-size: .9rem; line-height: 1.5; color: #52514e;}
.lab-facts {display: grid; grid-template-columns: auto 1fr; gap: 3px 12px; margin: 8px 0 0 !important; padding: 8px 0 0 !important; border-top: 1px dashed #e4e2dd; font-size: .82rem;}
.lab-facts dt {color: #7a7974; text-align: left; font-weight: 400; margin: 0; padding: 0;}
.lab-facts dd {margin: 0 !important; padding: 0; color: #1d1c1a; font-weight: 600;}

.lab-callout {
  display: flex; gap: 14px; align-items: flex-start; border-radius: 14px; padding: 14px 18px;
  border: 1px solid var(--line); background: var(--bg); margin: 4px 0 10px;
}
.lab-callout .material-symbols-rounded {color: var(--fg); font-size: 24px; line-height: 1.3;}
.lab-callout b {color: #1d1c1a;}
.lab-callout div {color: #3d3c39; font-size: .95rem; line-height: 1.5;}

.lab-badge {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px 4px 8px; border-radius: 999px;
  font-size: .85rem; font-weight: 650; color: var(--fg); background: var(--bg);
}
.lab-badge .material-symbols-rounded {font-size: 18px;}

.lab-meter {height: 6px; border-radius: 6px; background: #eeede9; overflow: hidden; margin-top: 4px;}
.lab-meter > span {display: block; height: 100%; border-radius: 6px; background: var(--accent, #2a78d6);}
.lab-rank {font-size: .75rem; font-weight: 700; color: #7a7974; letter-spacing: .05em;}
.lab-big {font-size: 1.5rem; font-weight: 750; color: #1d1c1a; line-height: 1.1;}
.lab-muted {color: #7a7974 !important; font-size: .82rem !important;}

.lab-flow {display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: .88rem;}
.lab-flow span.step {background: #ffffff; border: 1px solid #e4e2dd; border-radius: 10px; padding: 6px 12px; font-weight: 600; color: #3d3c39;}
.lab-flow span.arrow {color: #a9a8a2;}

.lab-side {font-size: .8rem; color: #5d5c58; line-height: 1.6; padding: 12px 14px; border-radius: 12px;
  background: #ffffff; border: 1px solid #e4e2dd;}
.lab-side b {color: #1d1c1a;}
.lab-side .live {display: inline-flex; align-items: center; gap: 6px; font-weight: 700; color: #0f7a52; font-size: .74rem;
  letter-spacing: .06em; text-transform: uppercase; margin-bottom: 4px;}
.lab-side .live i {width: 7px; height: 7px; border-radius: 50%; background: #1baf7a; box-shadow: 0 0 0 3px #d4f1e4;}
</style>
"""


def inject():
    st.html(CSS)


def _e(text):
    return escape(str(text))


def icon(name):
    return f'<span class="material-symbols-rounded">{_e(name)}</span>'


def hero(eyebrow, title, subtitle, chips=(), accent="#2a78d6"):
    """Page banner. `chips` are (label, value) pairs or (label, value, colour) triples."""
    chip_html = "".join(
        f'<span class="lab-chip">{f"<i style=background:{c[2]}></i>" if len(c) > 2 else ""}'
        f'{_e(c[0])} <b>{_e(c[1])}</b></span>' for c in chips)
    st.html(f'<div class="lab-hero" style="--accent:{accent}">'
            f'<div class="lab-eyebrow"><i></i>{_e(eyebrow)}</div>'
            f'<div class="lab-title">{_e(title)}</div><p class="lab-sub">{subtitle}</p>'
            f'{f"<div class=lab-chips>{chip_html}</div>" if chips else ""}</div>')


def section(title, subtitle="", accent="#2a78d6"):
    st.html(f'<div class="lab-section" style="--accent:{accent}"><h3>{_e(title)}</h3>'
            f'<span>{_e(subtitle)}</span></div>')


def card(title, body, accent="#e4e2dd", tag=None, facts=None, extra=""):
    """One card as an HTML string (combine several with `grid`). `body` may contain simple HTML."""
    head = f'<div class="lab-card-head"><h4>{_e(title)}</h4>{f"<span class=lab-tag>{_e(tag)}</span>" if tag else ""}</div>'
    dl = ("<dl class='lab-facts'>" + "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in facts) + "</dl>"
          if facts else "")
    return f'<div class="lab-card" style="--accent:{accent}">{head}<p>{body}</p>{dl}{extra}</div>'


def grid(cards, min_width=220):
    st.html(f'<div class="lab-grid" style="grid-template-columns:repeat(auto-fit,minmax({min_width}px,1fr))">'
            + "".join(cards) + "</div>")


def callout(title, body, kind="info", icon_name=None):
    palette = {"info": ("#2a78d6", "#eef4fc", "#cfe0f6", "lightbulb"),
               "win": ("#0f7a52", "#ecf8f2", "#c6ead8", "emoji_events")}
    if kind in STATUS:
        fg, bg, ic = STATUS[kind]
        line = bg
    else:
        fg, bg, line, ic = palette[kind]
    st.html(f'<div class="lab-callout" style="--fg:{fg};--bg:{bg};--line:{line}">{icon(icon_name or ic)}'
            f'<div><b>{_e(title)}</b><br>{body}</div></div>')


def badge(kind, text):
    fg, bg, ic = STATUS[kind]
    return f'<span class="lab-badge" style="--fg:{fg};--bg:{bg}">{icon(ic)}{_e(text)}</span>'


def meter(fraction, accent="#2a78d6"):
    pct = max(0.0, min(1.0, float(fraction))) * 100
    return f'<div class="lab-meter" style="--accent:{accent}"><span style="width:{pct:.1f}%"></span></div>'


def flow(steps):
    parts = []
    for i, s in enumerate(steps):
        if i:
            parts.append('<span class="arrow">→</span>')
        parts.append(f'<span class="step">{_e(s)}</span>')
    return f'<div class="lab-flow">{"".join(parts)}</div>'
