# src/styles.py
# The look and feel of Genrefier: colors, CSS, header and chart style.
# Theme: Burgundy + Black + Gold

import streamlit as st
import matplotlib.pyplot as plt

# ---------- Color palette ----------
BG = "#171719"            # black (page background)
CARD = "#4A1022"          # dark burgundy (cards, panels)
CARD_LIGHT = "#5C1A2D"
INK = "#171719"
VIOLET = "#722F45"        # light burgundy (borders, hover)
LILAC = "#C6A15B"         # gold (main accent; CNN color in charts)
TEXT = "#E8DFD5"          # cream
MUTED = "#B9A99B"
BAR_GRAY = "#7D5663"      # neutral bars
ROSE = "#D4788F"          # used to tell the MLP from the CNN

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #171719;
  --card: #4A1022;
  --card-light: #5C1A2D;
  --ink: #171719;
  --violet: #722F45;
  --lilac: #C6A15B;
  --text: #E8DFD5;
  --muted: #B9A99B;
  --line: rgba(198, 161, 91, 0.22);
}

html, body, .stApp, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
  background:
    radial-gradient(1000px 520px at 88% -8%, rgba(114, 47, 69, 0.38), transparent 60%),
    radial-gradient(800px 480px at -5% 105%, rgba(74, 16, 34, 0.45), transparent 60%),
    var(--bg);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; max-width: 1200px; }

h2, h3 {
  font-family: 'Anton', sans-serif !important;
  font-weight: 400 !important;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}

/* ---------- Header ---------- */
.gf-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 20px 28px; margin-bottom: 18px; border-radius: 22px;
  background: linear-gradient(120deg, rgba(114, 47, 69, 0.75), rgba(74, 16, 34, 0.95));
  border: 1px solid var(--line);
  position: relative; overflow: hidden;
}
.gf-header::after {
  content: ""; position: absolute; right: -50px; top: -70px;
  width: 280px; height: 280px; pointer-events: none;
  background: radial-gradient(circle, rgba(198, 161, 91, 0.20), transparent 65%);
}
.gf-brand { display: flex; align-items: center; gap: 18px; z-index: 1; }
.gf-logo { width: 62px; height: 62px; transition: transform 1s ease; }
.gf-header:hover .gf-logo { transform: rotate(180deg); }
.gf-name {
  font-family: 'Anton', sans-serif; font-size: 2.7rem; line-height: 1;
  letter-spacing: 0.09em; color: var(--lilac);
}
.gf-tag { color: var(--text); opacity: 0.8; margin-top: 6px; font-size: 1rem; }

.gf-eq { display: flex; align-items: flex-end; gap: 5px; height: 46px; z-index: 1; }
.gf-eq span {
  width: 6px; border-radius: 3px; height: 12px;
  background: linear-gradient(#E3C98F, #C6A15B);
  animation: gf-bounce 1.2s ease-in-out infinite;
}
.gf-eq span:nth-child(2) { animation-delay: 0.15s; }
.gf-eq span:nth-child(3) { animation-delay: 0.30s; }
.gf-eq span:nth-child(4) { animation-delay: 0.45s; }
.gf-eq span:nth-child(5) { animation-delay: 0.60s; }
.gf-eq span:nth-child(6) { animation-delay: 0.75s; }
@keyframes gf-bounce { 0%, 100% { height: 10px; } 50% { height: 44px; } }

/* ---------- Navigation (tabs styled as a nav bar) ---------- */
.stTabs [data-baseweb="tab-list"] {
  gap: 10px; padding: 8px; border-radius: 18px;
  background: var(--card); border: 1px solid var(--line);
}
.stTabs [data-baseweb="tab"] {
  height: 52px; padding: 0 28px; border-radius: 13px;
  background: transparent; color: var(--muted);
  transition: all 0.25s ease;
}
.stTabs [data-baseweb="tab"] p { font-weight: 600; font-size: 1.05rem; }
.stTabs [data-baseweb="tab"]:hover {
  background: rgba(198, 161, 91, 0.14); color: var(--text); transform: translateY(-1px);
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(120deg, #B08D45, #D9BC7C) !important;
  color: #171719 !important;
}
.stTabs [aria-selected="true"] p { color: #171719 !important; }
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none; }

/* ---------- Cards, upload box, buttons ---------- */
[data-testid="stMetric"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 16px;
  padding: 14px 18px; transition: transform 0.2s ease, border-color 0.2s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-2px); border-color: var(--lilac); }

[data-testid="stFileUploaderDropzone"] {
  border: 2px dashed var(--lilac); border-radius: 18px;
  background: rgba(198, 161, 91, 0.06); transition: all 0.25s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  background: rgba(198, 161, 91, 0.14); border-color: var(--text);
}

.stButton > button {
  border-radius: 999px; padding: 0.6rem 1.8rem; font-weight: 600;
  border: 1px solid var(--lilac); background: linear-gradient(120deg, #B08D45, #D9BC7C);
  color: #171719; transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.stButton > button:hover {
  transform: translateY(-2px); box-shadow: 0 8px 22px rgba(198, 161, 91, 0.35);
  color: #171719; border-color: #E3C98F;
}

/* Info / success / warning / error boxes */
[data-testid="stAlert"], [data-testid="stAlertContainer"], div[data-baseweb="notification"] {
  border-radius: 14px !important; background: rgba(114, 47, 69, 0.35) !important;
  border: 1px solid rgba(198, 161, 91, 0.30) !important; color: #E8DFD5 !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] div,
[data-testid="stAlertContainer"] p, [data-testid="stAlertContainer"] div { color: #E8DFD5 !important; }

[data-testid="stExpander"] { border-radius: 14px; border: 1px solid var(--line); background: var(--card); }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 18px; }

/* Prediction badge */
.badge {
  background: rgba(198, 161, 91, 0.14); color: var(--lilac);
  font-family: 'Anton', sans-serif; font-size: 2.2rem; letter-spacing: 0.08em;
  padding: 10px 18px; border-radius: 14px; text-align: center;
}
.conf { text-align: center; color: var(--muted); margin: 6px 0 10px; }

/* ---------- Small screens ---------- */
@media (max-width: 768px) {
  .gf-header { padding: 14px 16px; }
  .gf-name { font-size: 1.9rem; }
  .gf-tag { font-size: 0.85rem; }
  .gf-logo { width: 44px; height: 44px; }
  .gf-eq { display: none; }
  .stTabs [data-baseweb="tab"] { padding: 0 14px; height: 46px; }
  .stTabs [data-baseweb="tab"] p { font-size: 0.95rem; }
}
</style>
"""

_HEADER = """<div class="gf-header">
<div class="gf-brand">
<svg class="gf-logo" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg">
<circle cx="24" cy="24" r="22" fill="#171719" stroke="#C6A15B" stroke-width="1.5"/>
<circle cx="24" cy="24" r="17" fill="none" stroke="#5C1A2D" stroke-width="1"/>
<circle cx="24" cy="24" r="12.5" fill="none" stroke="#5C1A2D" stroke-width="1"/>
<path d="M9 15 A17 17 0 0 1 21 7" stroke="#E8DFD5" stroke-opacity="0.4" stroke-width="1.6" fill="none" stroke-linecap="round"/>
<circle cx="24" cy="24" r="7.5" fill="#722F45"/>
<circle cx="24" cy="24" r="1.7" fill="#C6A15B"/>
</svg>
<div>
<div class="gf-name">GENREFIER</div>
<div class="gf-tag">Discover the identity behind every sound.</div>
</div>
</div>
<div class="gf-eq"><span></span><span></span><span></span><span></span><span></span><span></span></div>
</div>"""


def apply_theme():
    """Adds the Genrefier CSS to the page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def render_header():
    """Shows the logo, the name and the tagline."""
    st.markdown(_HEADER, unsafe_allow_html=True)


def set_chart_style():
    """Makes every Matplotlib chart match the dark theme."""
    plt.rcParams.update({
        "figure.facecolor": CARD,
        "axes.facecolor": CARD,
        "savefig.facecolor": CARD,
        "axes.edgecolor": BAR_GRAY,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })