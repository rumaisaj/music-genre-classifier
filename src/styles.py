# src/styles.py
# The look and feel of Genrefier: colors, CSS, header and chart style.

import streamlit as st
import matplotlib.pyplot as plt

# ---------- Color palette (taken from the inspiration picture) ----------
BG = "#2B2830"
CARD = "#36323D"
CARD_LIGHT = "#3F3A48"
INK = "#141216"
VIOLET = "#7A6A9E"
LILAC = "#A99BC7"
TEXT = "#EDEAF3"
MUTED = "#A8A2B5"
BAR_GRAY = "#5A5466"
ROSE = "#D98BA9"          # used later to tell the MLP and CNN apart

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #2B2830;
  --card: #36323D;
  --card-light: #3F3A48;
  --ink: #141216;
  --violet: #7A6A9E;
  --lilac: #A99BC7;
  --text: #EDEAF3;
  --muted: #A8A2B5;
  --line: rgba(237, 234, 243, 0.10);
}

html, body, .stApp, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
  background:
    radial-gradient(1000px 520px at 88% -8%, rgba(169, 155, 199, 0.18), transparent 60%),
    radial-gradient(800px 480px at -5% 105%, rgba(122, 106, 158, 0.16), transparent 60%),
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
  background: linear-gradient(120deg, rgba(122, 106, 158, 0.40), rgba(54, 50, 61, 0.92));
  border: 1px solid var(--line);
  position: relative; overflow: hidden;
}
.gf-header::after {
  content: ""; position: absolute; right: -50px; top: -70px;
  width: 280px; height: 280px; pointer-events: none;
  background: radial-gradient(circle, rgba(237, 234, 243, 0.14), transparent 65%);
}
.gf-brand { display: flex; align-items: center; gap: 18px; z-index: 1; }
.gf-logo { width: 62px; height: 62px; transition: transform 1s ease; }
.gf-header:hover .gf-logo { transform: rotate(180deg); }
.gf-name {
  font-family: 'Anton', sans-serif; font-size: 2.7rem; line-height: 1;
  letter-spacing: 0.09em; color: var(--text);
}
.gf-tag { color: var(--muted); margin-top: 6px; font-size: 1rem; }

.gf-eq { display: flex; align-items: flex-end; gap: 5px; height: 46px; z-index: 1; }
.gf-eq span {
  width: 6px; border-radius: 3px; height: 12px;
  background: linear-gradient(var(--lilac), var(--violet));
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
  background: rgba(169, 155, 199, 0.14); color: var(--text); transform: translateY(-1px);
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(120deg, var(--violet), var(--lilac)) !important;
  color: #1B1820 !important;
}
.stTabs [aria-selected="true"] p { color: #1B1820 !important; }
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
  background: rgba(169, 155, 199, 0.07); transition: all 0.25s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  background: rgba(169, 155, 199, 0.15); border-color: var(--text);
}

.stButton > button {
  border-radius: 999px; padding: 0.6rem 1.8rem; font-weight: 600;
  border: 1px solid var(--lilac); background: linear-gradient(120deg, var(--violet), var(--lilac));
  color: #1B1820; transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 22px rgba(169, 155, 199, 0.35); }

[data-testid="stAlert"] { border-radius: 14px; }
[data-testid="stExpander"] { border-radius: 14px; border: 1px solid var(--line); background: var(--card); }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 18px; }

/* Prediction badge (will be redesigned in Section D) */
.badge {
  background: rgba(169, 155, 199, 0.16); color: var(--lilac);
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
<circle cx="24" cy="24" r="22" fill="#141216" stroke="#A99BC7" stroke-width="1.5"/>
<circle cx="24" cy="24" r="17" fill="none" stroke="#3F3A48" stroke-width="1"/>
<circle cx="24" cy="24" r="12.5" fill="none" stroke="#3F3A48" stroke-width="1"/>
<path d="M9 15 A17 17 0 0 1 21 7" stroke="#EDEAF3" stroke-opacity="0.35" stroke-width="1.6" fill="none" stroke-linecap="round"/>
<circle cx="24" cy="24" r="7.5" fill="#7A6A9E"/>
<circle cx="24" cy="24" r="1.7" fill="#141216"/>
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