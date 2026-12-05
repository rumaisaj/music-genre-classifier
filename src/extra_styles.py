# src/extra_styles.py
# Extra CSS for the prediction result card, dashboard cards and section titles.

import streamlit as st

_CSS = """
<style>
.gf-section { margin: 28px 0 10px; }
.gf-section-title {
  font-family: 'Anton', sans-serif; font-size: 1.7rem; letter-spacing: 0.06em;
  text-transform: uppercase; color: #EDEAF3;
}
.gf-section-sub { color: #A8A2B5; margin-top: 2px; font-size: 0.95rem; }

/* ---------- Prediction result card ---------- */
.gf-result {
  position: relative; overflow: hidden; display: flex; align-items: center; gap: 28px;
  padding: 28px 34px; margin: 8px 0 14px; border-radius: 24px;
  background: linear-gradient(120deg, rgba(122, 106, 158, 0.55), rgba(54, 50, 61, 0.95));
  border: 1px solid rgba(237, 234, 243, 0.14);
  box-shadow: 0 12px 40px rgba(0, 0, 0, 0.28);
  animation: gf-pop 0.6s ease both;
}
.gf-result::after {
  content: ""; position: absolute; right: -60px; top: -80px; width: 300px; height: 300px;
  pointer-events: none;
  background: radial-gradient(circle, rgba(237, 234, 243, 0.13), transparent 65%);
}
.gf-result-icon {
  flex: none; width: 112px; height: 112px; border-radius: 50%; font-size: 3.6rem;
  display: flex; align-items: center; justify-content: center;
  background: radial-gradient(circle at 35% 30%, #3F3A48, #141216);
  border: 2px solid #A99BC7; animation: gf-glow 2.4s ease-in-out infinite;
}
.gf-result-body { flex: 1; z-index: 1; }
.gf-result-label { color: #A8A2B5; font-size: 0.85rem; letter-spacing: 0.18em; text-transform: uppercase; }
.gf-result-genre {
  font-family: 'Anton', sans-serif; font-size: 4rem; line-height: 1.05;
  letter-spacing: 0.06em; color: #EDEAF3;
}
.gf-result-conf { color: #A99BC7; font-weight: 600; margin: 4px 0 12px; }
.gf-meter {
  height: 10px; border-radius: 999px; background: rgba(237, 234, 243, 0.12);
  overflow: hidden; max-width: 460px;
}
.gf-meter span {
  display: block; height: 100%; border-radius: 999px;
  background: linear-gradient(90deg, #7A6A9E, #A99BC7);
}
@keyframes gf-pop {
  from { opacity: 0; transform: translateY(14px) scale(0.98); }
  to { opacity: 1; transform: none; }
}
@keyframes gf-glow {
  0%, 100% { box-shadow: 0 0 14px rgba(169, 155, 199, 0.25); }
  50% { box-shadow: 0 0 34px rgba(169, 155, 199, 0.55); }
}

/* ---------- Dashboard KPI cards ---------- */
.gf-kpi {
  background: #36323D; border: 1px solid rgba(237, 234, 243, 0.10);
  border-top: 4px solid var(--accent); border-radius: 18px; padding: 16px 20px;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.gf-kpi:hover { transform: translateY(-3px); box-shadow: 0 10px 26px rgba(0, 0, 0, 0.3); }
.gf-kpi-label { color: #A8A2B5; font-size: 0.82rem; letter-spacing: 0.14em; text-transform: uppercase; }
.gf-kpi-value { font-family: 'Anton', sans-serif; font-size: 2.6rem; color: var(--accent); line-height: 1.15; }
.gf-kpi-sub { color: #A8A2B5; font-size: 0.85rem; }

@media (max-width: 768px) {
  .gf-result { flex-direction: column; text-align: center; padding: 22px 18px; }
  .gf-result-genre { font-size: 2.6rem; }
  .gf-result-icon { width: 88px; height: 88px; font-size: 2.8rem; }
  .gf-meter { margin: 0 auto; }
}
</style>
"""


def apply_extra_theme():
    st.markdown(_CSS, unsafe_allow_html=True)


def section_title(title, sub=""):
    sub_html = f'<div class="gf-section-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="gf-section"><div class="gf-section-title">{title}</div>{sub_html}</div>',
        unsafe_allow_html=True)


def kpi_card(label, value, sub, color):
    return (f'<div class="gf-kpi" style="--accent:{color}">'
            f'<div class="gf-kpi-label">{label}</div>'
            f'<div class="gf-kpi-value">{value}</div>'
            f'<div class="gf-kpi-sub">{sub}</div></div>')