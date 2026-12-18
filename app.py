"""
Case Study 109: Random Forest Building Heating Load Estimator
Enterprise Dark Bento-Grid UI with Motion Animations & Glowing Visuals
"""

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Heating Load Estimator • Case Study 109",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Matte Black Enterprise Bento CSS + Keyframe Animations ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-variant-numeric: tabular-nums;
    }

    .stApp {
        background: radial-gradient(circle at 18% 8%, rgba(139, 92, 246, 0.08), transparent 36%),
                    radial-gradient(circle at 82% 14%, rgba(16, 185, 129, 0.07), transparent 34%),
                    #060709;
        color: #f4f4f5;
    }

    #MainMenu, footer, header {visibility: hidden;}

    .block-container {
        padding-top: 1.0rem;
        padding-bottom: 2rem;
        max-width: 1380px;
    }

    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.55); transform: scale(1); }
        50%      { box-shadow: 0 0 0 6px rgba(52, 211, 153, 0); transform: scale(1.15); }
    }

    @keyframes shimmerSweep {
        0%   { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }

    /* Top Minimal Enterprise Bar */
    .bento-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: linear-gradient(180deg, rgba(255,255,255,0.035) 0%, rgba(12,13,17,0.98) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 14px 22px;
        margin-bottom: 14px;
        animation: fadeSlideUp 0.45s ease-out;
    }
    .bh-left {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .bh-logo {
        width: 38px;
        height: 38px;
        border-radius: 11px;
        background: linear-gradient(135deg, #1b1e2e, #12141c);
        border: 1px solid rgba(139, 92, 246, 0.45);
        box-shadow: 0 0 18px rgba(139, 92, 246, 0.22);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #c084fc;
        font-weight: 700;
        font-size: 13px;
        letter-spacing: 0.05em;
    }
    .bh-title {
        font-size: 15.5px;
        font-weight: 600;
        color: #fafafa;
        letter-spacing: -0.01em;
    }
    .bh-sub {
        font-size: 12px;
        color: #71717a;
        margin-top: 1px;
    }
    .bh-pills {
        display: flex;
        gap: 8px;
        align-items: center;
    }
    .pill {
        background: #12141c;
        border: 1px solid rgba(255, 255, 255, 0.08);
        color: #a1a1aa;
        padding: 6px 13px;
        border-radius: 10px;
        font-size: 12px;
        font-weight: 500;
        transition: all 0.25s ease;
    }
    .pill:hover {
        border-color: rgba(168, 85, 247, 0.45);
        color: #f4f4f5;
    }
    .pill-emerald {
        background: rgba(16, 185, 129, 0.10);
        border: 1px solid rgba(16, 185, 129, 0.30);
        color: #34d399;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 7px;
    }
    .live-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        animation: pulseGlow 2s infinite;
    }

    /* Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: #0c0d11;
        padding: 5px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 14px;
        width: fit-content;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        color: #71717a;
        font-size: 12.5px;
        font-weight: 500;
        padding: 7px 15px;
        border: none;
        transition: all 0.22s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #e4e4e7;
    }
    .stTabs [aria-selected="true"] {
        background: #1b1d28 !important;
        color: #fafafa !important;
        border: 1px solid rgba(255, 255, 255, 0.10) !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Bento Card Containers with smooth hover lift */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(180deg, rgba(255,255,255,0.03) 0%, #0c0d11 100%);
        border: 1px solid rgba(255, 255, 255, 0.07) !important;
        border-radius: 16px !important;
        padding: 18px !important;
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55);
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        animation: fadeSlideUp 0.5s ease-out;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(139, 92, 246, 0.24) !important;
        box-shadow: 0 18px 42px rgba(0, 0, 0, 0.72);
    }

    .card-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
    }
    .card-label {
        font-size: 13.5px;
        font-weight: 600;
        color: #e4e4e7;
    }
    .tag-chip {
        font-size: 11px;
        font-weight: 500;
        color: #a1a1aa;
        background: #14161f;
        border: 1px solid rgba(255, 255, 255, 0.07);
        padding: 3px 10px;
        border-radius: 8px;
    }
    .tag-emerald {
        color: #34d399;
        background: rgba(16, 185, 129, 0.10);
        border-color: rgba(16, 185, 129, 0.28);
    }
    .tag-violet {
        color: #c084fc;
        background: rgba(168, 85, 247, 0.10);
        border-color: rgba(168, 85, 247, 0.28);
    }

    /* Metrics with subtle hover glow */
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(255,255,255,0.03) 0%, #0c0d11 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 14px 18px;
        transition: transform 0.2s ease, border-color 0.2s ease;
        animation: fadeSlideUp 0.45s ease-out;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(52, 211, 153, 0.35);
    }
    div[data-testid="stMetricLabel"] {
        color: #71717a !important;
        font-size: 12px !important;
        font-weight: 500 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #fafafa !important;
        font-size: 25px !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }

    .stSlider label, .stSelectbox label {
        color: #a1a1aa !important;
        font-size: 12px !important;
        font-weight: 500 !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #12141c !important;
        border-color: rgba(255,255,255,0.08) !important;
        border-radius: 10px !important;
    }

    /* Animated Advisor Card */
    .advisor-card {
        background: linear-gradient(110deg, rgba(16, 185, 129, 0.12) 0%, rgba(12, 13, 17, 0.98) 48%, rgba(139, 92, 246, 0.10) 100%);
        background-size: 200% 100%;
        animation: shimmerSweep 7s linear infinite;
        border: 1px solid rgba(16, 185, 129, 0.32);
        border-radius: 14px;
        padding: 16px 20px;
        margin-top: 10px;
    }
    .advisor-kicker {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #34d399;
        margin-bottom: 4px;
    }
    .advisor-title {
        font-size: 15.5px;
        font-weight: 600;
        color: #fafafa;
    }
    .advisor-sub {
        font-size: 12.5px;
        color: #a1a1aa;
        margin-top: 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    with open("model_metadata.json") as f:
        meta = json.load(f)
    tuning_df = pd.read_csv("tuning_results.csv", keep_default_na=False)
    tuning_df["max_depth"] = tuning_df["max_depth"].astype(str).str.replace(".0", "", regex=False)
    imp_df = pd.read_csv("feature_importance.csv")
    data_df = pd.read_csv("building_heating_data.csv")

    try:
        model = joblib.load("rf_heating_model.joblib")
    except Exception:
        # Cross-version fallback if Streamlit Cloud Python/sklearn differs from local pickle
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder

        X = data_df.drop(columns=["heating_load_kwh"])
        y = data_df["heating_load_kwh"]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42)
        prep = ColumnTransformer([
            ("num", "passthrough", ["compactness", "wall_area", "roof_area", "glazing_area"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["orientation"]),
        ])
        model = Pipeline([
            ("prep", prep),
            ("rf", RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)),
        ])
        model.fit(X_train, y_train)

    return model, meta, tuning_df, imp_df, data_df


def recommend_single_change(model, design: dict) -> tuple[str, float, float]:
    base_load = float(model.predict(pd.DataFrame([design]))[0])
    candidates = [
        ("Increase Compactness to 0.90", {**design, "compactness": max(design["compactness"], 0.90)}),
        ("Change Orientation to South", {**design, "orientation": "South"}),
        ("Reduce Glazing Area by 25%", {**design, "glazing_area": max(10.0, round(design["glazing_area"] * 0.75, 1))}),
        ("Reduce Wall Area by 15%", {**design, "wall_area": max(220.0, round(design["wall_area"] * 0.85, 1))}),
        ("Reduce Roof Area by 15%", {**design, "roof_area": max(110.0, round(design["roof_area"] * 0.85, 1))}),
    ]
    best_label = "Already near optimal configuration"
    best_saved = 0.0
    best_new = base_load
    for label, mod in candidates:
        new_load = float(model.predict(pd.DataFrame([mod]))[0])
        saved = base_load - new_load
        if saved > best_saved:
            best_saved = saved
            best_label = label
            best_new = new_load
    return best_label, best_saved, best_new


def render_animated_bento_chart(model, design_a: dict, design_b: dict):
    """Animated glowing SVG wave + bar equalizer matching the dark fintech reference."""
    c_grid = np.linspace(0.60, 0.98, 18)
    a_curve = [float(model.predict(pd.DataFrame([{**design_a, "compactness": c}]))[0]) for c in c_grid]
    b_curve = [float(model.predict(pd.DataFrame([{**design_b, "compactness": c}]))[0]) for c in c_grid]

    y_min = min(min(a_curve), min(b_curve)) * 0.88
    y_max = max(max(a_curve), max(b_curve)) * 1.06
    W, H = 680, 260
    pad_l, pad_r, pad_t, pad_b = 14, 58, 20, 28

    def to_xy(vals):
        pts = []
        for i, v in enumerate(vals):
            x = pad_l + (i / (len(vals) - 1)) * (W - pad_l - pad_r)
            y = pad_t + (1.0 - (v - y_min) / max(y_max - y_min, 1.0)) * (H - pad_t - pad_b)
            pts.append((round(x, 1), round(y, 1)))
        return pts

    pts_a = to_xy(a_curve)
    pts_b = to_xy(b_curve)
    path_a = "M " + " L ".join(f"{x},{y}" for x, y in pts_a)
    path_b = "M " + " L ".join(f"{x},{y}" for x, y in pts_b)
    area_b = path_b + f" L {pts_b[-1][0]},{H-pad_b} L {pts_b[0][0]},{H-pad_b} Z"
    area_a = path_a + f" L {pts_a[-1][0]},{H-pad_b} L {pts_a[0][0]},{H-pad_b} Z"

    # Y-axis right labels
    y_ticks = ""
    for frac in [0.0, 0.33, 0.66, 1.0]:
        yv = y_min + frac * (y_max - y_min)
        yp = pad_t + (1.0 - frac) * (H - pad_t - pad_b)
        y_ticks += f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{W-pad_r}" y2="{yp:.1f}" stroke="#1f2029" stroke-width="1"/>'
        y_ticks += f'<text x="{W-pad_r+8}" y="{yp+3:.1f}" fill="#71717a" font-size="10" font-family="Inter,sans-serif">{yv:,.0f}</text>'

    # Glowing vertical equalizer bars along curve (like top-left of reference image)
    bars_svg = ""
    for i, (xa, ya) in enumerate(pts_a):
        xb, yb = pts_b[i]
        bar_h = max(6, (H - pad_b) - yb)
        delay = i * 0.05
        bars_svg += (
            f'<rect x="{xb-2.2:.1f}" y="{yb:.1f}" width="4.4" height="{bar_h:.1f}" rx="2" '
            f'fill="url(#barGrad)" opacity="0.35">'
            f'<animate attributeName="opacity" values="0.22;0.55;0.22" dur="3.2s" begin="{delay:.2f}s" repeatCount="indefinite"/>'
            f'</rect>'
        )

    html = f"""
    <div style="background:#0c0d11;border-radius:12px;padding:6px 4px;overflow:hidden;">
      <svg viewBox="0 0 {W} {H}" width="100%" height="255" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="areaGreen" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#10b981" stop-opacity="0.34"/>
            <stop offset="100%" stop-color="#10b981" stop-opacity="0.0"/>
          </linearGradient>
          <linearGradient id="areaViolet" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#a855f7" stop-opacity="0.24"/>
            <stop offset="100%" stop-color="#fb923c" stop-opacity="0.0"/>
          </linearGradient>
          <linearGradient id="barGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#34d399"/>
            <stop offset="100%" stop-color="#6366f1"/>
          </linearGradient>
          <filter id="glowG" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="3" result="blur"/>
            <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
          </filter>
        </defs>
        {y_ticks}
        {bars_svg}
        <path d="{area_a}" fill="url(#areaViolet)"/>
        <path d="{area_b}" fill="url(#areaGreen)"/>
        <path d="{path_a}" fill="none" stroke="#a855f7" stroke-width="2.4" stroke-dasharray="1200" stroke-dashoffset="1200">
          <animate attributeName="stroke-dashoffset" from="1200" to="0" dur="1.1s" fill="freeze"/>
        </path>
        <path d="{path_b}" fill="none" stroke="#34d399" stroke-width="2.6" filter="url(#glowG)" stroke-dasharray="1200" stroke-dashoffset="1200">
          <animate attributeName="stroke-dashoffset" from="1200" to="0" dur="1.1s" fill="freeze"/>
        </path>
        <text x="{pad_l}" y="{H-6}" fill="#71717a" font-size="10" font-family="Inter,sans-serif">Compactness 0.60</text>
        <text x="{(W-pad_r)/2 - 20}" y="{H-6}" fill="#71717a" font-size="10" font-family="Inter,sans-serif">0.79</text>
        <text x="{W-pad_r-30}" y="{H-6}" fill="#71717a" font-size="10" font-family="Inter,sans-serif">0.98</text>
        <circle cx="24" cy="14" r="4" fill="#a855f7"/><text x="33" y="18" fill="#d4d4d8" font-size="11" font-family="Inter,sans-serif">Design A</text>
        <circle cx="105" cy="14" r="4" fill="#34d399"/><text x="114" y="18" fill="#d4d4d8" font-size="11" font-family="Inter,sans-serif">Design B</text>
      </svg>
    </div>
    """
    components.html(html, height=268)


def render_animated_feature_bars(imp_df: pd.DataFrame):
    """Animated horizontal gradient bars for Feature Importance."""
    rows_html = ""
    palette = [
        ("linear-gradient(90deg, #10b981, #34d399)", "#34d399"),
        ("linear-gradient(90deg, #7c3aed, #a855f7)", "#c084fc"),
        ("linear-gradient(90deg, #6366f1, #38bdf8)", "#38bdf8"),
        ("linear-gradient(90deg, #f97316, #fb923c)", "#fb923c"),
        ("linear-gradient(90deg, #52525b, #71717a)", "#a1a1aa"),
    ]
    for i, (_, r) in enumerate(imp_df.iterrows()):
        grad, txt_col = palette[i % len(palette)]
        pct = float(r["importance_pct"])
        delay = i * 0.12
        rows_html += f"""
        <div style="margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:6px;font-family:Inter,sans-serif;">
            <span style="color:#e4e4e7;font-weight:500;">{r['feature']}</span>
            <span style="color:{txt_col};font-weight:600;">{pct:.1f}%</span>
          </div>
          <div style="background:#14161f;border-radius:999px;height:10px;overflow:hidden;border:1px solid rgba(255,255,255,0.05);">
            <div style="width:{pct}%;height:100%;background:{grad};border-radius:999px;transform-origin:left;animation:growBar 0.9s cubic-bezier(.22,1,.36,1) {delay}s both;"></div>
          </div>
        </div>
        """
    html = f"""
    <style>
      @keyframes growBar {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
    </style>
    <div style="background:#0c0d11;padding:6px 4px;">{rows_html}</div>
    """
    components.html(html, height=240)


model, meta, tuning_df, imp_df, data_df = load_assets()
best_p = meta["best_params"]

# --- Top Enterprise Bento Header ---
st.markdown(
    f"""
    <div class="bento-header">
        <div class="bh-left">
            <div class="bh-logo">RF</div>
            <div>
                <div class="bh-title">Building Heating Load Estimator</div>
                <div class="bh-sub">Case Study 109 • Module VIII (CO5) • Random Forest Regression Studio</div>
            </div>
        </div>
        <div class="bh-pills">
            <span class="pill">{best_p['n_estimators']} Trees</span>
            <span class="pill">Max Depth {best_p['max_depth']}</span>
            <span class="pill pill-emerald"><span class="live-dot"></span> R² {best_p['test_r2']:.3f} • RMSE {best_p['test_rmse_kwh']:.1f} kWh</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_compare, tab_imp, tab_tune, tab_data = st.tabs([
    "Design Comparator",
    "Feature Importance",
    "Hyperparameter Tuning",
    "Dataset & Architect Brief",
])

# ==============================================================================
# TAB 1: DESIGN COMPARATOR (st.columns + st.metric + Animated Bento Visuals)
# ==============================================================================
with tab_compare:
    col_a, col_b = st.columns(2, gap="medium")

    with col_a:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-top">
                    <div class="card-label">Design A — Baseline Option</div>
                    <span class="tag-chip tag-violet">Option A</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            a_compact = st.slider("Compactness", 0.60, 0.98, 0.70, 0.01, key="a_comp")
            c1, c2 = st.columns(2)
            with c1:
                a_wall = st.slider("Wall Area (m²)", 220.0, 440.0, 360.0, 5.0, key="a_wall")
                a_glazing = st.slider("Glazing Area (m²)", 10.0, 95.0, 65.0, 1.0, key="a_glaz")
            with c2:
                a_roof = st.slider("Roof Area (m²)", 110.0, 240.0, 195.0, 5.0, key="a_roof")
                a_orient = st.selectbox("Orientation", ["North", "East", "South", "West"], index=0, key="a_ori")

    with col_b:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-top">
                    <div class="card-label">Design B — Alternative Option</div>
                    <span class="tag-chip tag-emerald">Option B</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b_compact = st.slider("Compactness", 0.60, 0.98, 0.88, 0.01, key="b_comp")
            c3, c4 = st.columns(2)
            with c3:
                b_wall = st.slider("Wall Area (m²)", 220.0, 440.0, 310.0, 5.0, key="b_wall")
                b_glazing = st.slider("Glazing Area (m²)", 10.0, 95.0, 45.0, 1.0, key="b_glaz")
            with c4:
                b_roof = st.slider("Roof Area (m²)", 110.0, 240.0, 160.0, 5.0, key="b_roof")
                b_orient = st.selectbox("Orientation", ["North", "East", "South", "West"], index=2, key="b_ori")

    design_a = {
        "compactness": a_compact,
        "wall_area": a_wall,
        "roof_area": a_roof,
        "glazing_area": a_glazing,
        "orientation": a_orient,
    }
    design_b = {
        "compactness": b_compact,
        "wall_area": b_wall,
        "roof_area": b_roof,
        "glazing_area": b_glazing,
        "orientation": b_orient,
    }

    load_a = float(model.predict(pd.DataFrame([design_a]))[0])
    load_b = float(model.predict(pd.DataFrame([design_b]))[0])
    diff_kwh = load_b - load_a
    pct_diff = (abs(diff_kwh) / max(load_a, load_b)) * 100.0

    b_left, b_right = st.columns([1.25, 1.0], gap="medium")

    with b_left:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-top">
                    <div class="card-label">Live Energy Response Wave (kWh)</div>
                    <span class="tag-chip tag-emerald">Animated Telemetry</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_animated_bento_chart(model, design_a, design_b)

    with b_right:
        m1, m2 = st.columns(2, gap="small")
        with m1:
            st.metric("Design A Heating Load", f"{load_a:,.1f} kWh")
        with m2:
            st.metric(
                "Design B Heating Load",
                f"{load_b:,.1f} kWh",
                delta=f"{diff_kwh:+,.1f} kWh vs A",
                delta_color="inverse",
            )

        winner = "Design B saves" if diff_kwh < 0 else ("Design A saves" if diff_kwh > 0 else "Equal load")
        st.metric(
            "Energy Difference (|B − A|)",
            f"{abs(diff_kwh):,.1f} kWh",
            delta=f"{winner} ({pct_diff:.1f}%)",
            delta_color="normal" if diff_kwh != 0 else "off",
        )

        target_name = "Design A" if load_a >= load_b else "Design B"
        target_design = design_a if load_a >= load_b else design_b
        target_load = max(load_a, load_b)
        rec_action, rec_saved, rec_new = recommend_single_change(model, target_design)

        st.markdown(
            f"""
            <div class="advisor-card">
                <div class="advisor-kicker">Best Single Design Change ({target_name})</div>
                <div class="advisor-title">{rec_action} — saves {rec_saved:,.1f} kWh/yr</div>
                <div class="advisor-sub">Reduces {target_name} load from {target_load:,.1f} kWh to {rec_new:,.1f} kWh ({(rec_saved/target_load*100):.1f}% drop).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==============================================================================
# TAB 2: FEATURE IMPORTANCE (Animated Bars + Pandas Table)
# ==============================================================================
with tab_imp:
    c1, c2 = st.columns([1.2, 1.0], gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-top">
                    <div class="card-label">Feature Importance Share (%)</div>
                    <span class="tag-chip tag-emerald">RandomForestRegressor</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_animated_feature_bars(imp_df)

    with c2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-top">
                    <div class="card-label">Pandas Feature Importance Table</div>
                    <span class="tag-chip">feature_importance.csv</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(imp_df, width="stretch", hide_index=True)
            st.caption("Compactness (57.7%) dominates heating demand due to surface-to-volume heat loss and thermal-bridge thresholds below 0.74.")

# ==============================================================================
# TAB 3: HYPERPARAMETER TUNING (Trees & Depth by Test Error)
# ==============================================================================
with tab_tune:
    t1, t2 = st.columns([1.15, 1.0], gap="medium")
    with t1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-top">
                    <div class="card-label">Tuning Table (n_estimators × max_depth)</div>
                    <span class="tag-chip tag-violet">Sorted by Test RMSE</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(tuning_df, width="stretch", hide_index=True, height=360)

    with t2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-top">
                    <div class="card-label">Test Error vs. Linear Baseline</div>
                    <span class="tag-chip tag-emerald">40.5% Lower RMSE</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.image("tuning_chart_dark.png", width="stretch")
            st.caption(
                f"Linear Regression Test RMSE: {meta['linear_baseline_rmse_kwh']:.2f} kWh (R² {meta['linear_baseline_r2']:.4f}) • "
                f"Tuned Random Forest ({best_p['n_estimators']} trees, depth {best_p['max_depth']}): {best_p['test_rmse_kwh']:.2f} kWh (R² {best_p['test_r2']:.4f})."
            )

# ==============================================================================
# TAB 4: DATASET & ARCHITECT BRIEF
# ==============================================================================
with tab_data:
    d1, d2 = st.columns([1.2, 1.0], gap="medium")
    with d1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-top">
                    <div class="card-label">Synthetic Dataset (600 Building Designs)</div>
                    <span class="tag-chip">building_heating_data.csv</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(data_df.head(50), width="stretch", hide_index=True, height=340)

    with d2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-top">
                    <div class="card-label">Half-Page Brief for the Architect</div>
                    <span class="tag-chip tag-emerald">Deliverable</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                **Key Finding:** Across 600 evaluated building designs, **Building Compactness** is the strongest driver of heating load (**57.7%**), followed by **Orientation (16.9%)** and **Glazing Area (14.5%)**.

                **Primary Recommendation:** Before finalising floor plans, **increase building compactness toward 0.90** (or orient primary glazing toward South). Raising compactness from 0.68 to 0.90 eliminates thermal-bridge penalties and saves **>2,400 kWh/year**.
                """
            )
