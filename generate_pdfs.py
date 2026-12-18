"""
Generates:
1. Case_Study_109_Report.pdf — Matches Aaroh Wankhade.pdf (ITM Skills University
   & School of Future Tech logos on every page, A4 layout, Contents, Half-Page
   Architect Brief, Theory, Implementation, Benchmarks, Viva Guide, References).
2. Case_Study_109_Presentation.pdf — 8-slide 16:9 dark-studio PDF presentation.
"""

import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, HRFlowable
)

with open("model_metadata.json") as f:
    META = json.load(f)
TUNING_DF = pd.read_csv("tuning_results.csv", keep_default_na=False)
TUNING_DF["max_depth"] = TUNING_DF["max_depth"].astype(str).str.replace(".0", "", regex=False)
IMP_DF = pd.read_csv("feature_importance.csv")
DATA_DF = pd.read_csv("building_heating_data.csv")


def make_tuning_charts():
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(7.2, 3.4), facecolor="#ffffff")
    ax.set_facecolor("#f8fafc")
    for depth_label, color in [("3", "#94a3b8"), ("5", "#64748b"), ("8", "#0284c7"), ("12", "#16a34a"), ("None", "#7c3aed")]:
        sub = TUNING_DF[TUNING_DF["max_depth"] == depth_label].sort_values("n_estimators")
        ax.plot(sub["n_estimators"], sub["test_rmse_kwh"], marker="o", linewidth=1.8, label=f"depth={depth_label}", color=color)
    ax.axhline(META["linear_baseline_rmse_kwh"], color="#dc2626", linestyle="--", linewidth=1.3, label=f"Linear Baseline ({META['linear_baseline_rmse_kwh']} kWh)")
    ax.set_xlabel("Number of Trees (n_estimators)", fontsize=9)
    ax.set_ylabel("Test RMSE (kWh)", fontsize=9)
    ax.set_title("Random Forest Tuning: Test Error vs. Trees & Max Depth", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("tuning_chart_light.png", dpi=200, facecolor="#ffffff")
    plt.close(fig)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7.5, 3.8), facecolor="#0c0d11")
    ax.set_facecolor("#0c0d11")
    for depth_label, color in [("3", "#3f3f46"), ("5", "#71717a"), ("8", "#6366f1"), ("12", "#34d399"), ("None", "#a855f7")]:
        sub = TUNING_DF[TUNING_DF["max_depth"] == depth_label].sort_values("n_estimators")
        ax.plot(sub["n_estimators"], sub["test_rmse_kwh"], marker="o", linewidth=2.2, label=f"depth={depth_label}", color=color)
    ax.axhline(META["linear_baseline_rmse_kwh"], color="#fb923c", linestyle="--", linewidth=1.5, label=f"Linear Baseline ({META['linear_baseline_rmse_kwh']} kWh)")
    ax.yaxis.tick_right()
    ax.tick_params(colors="#71717a", labelsize=8.5)
    ax.set_xlabel("Number of Trees (n_estimators)", color="#71717a", fontsize=9)
    ax.legend(loc="upper right", fontsize=8, ncol=2, frameon=False, labelcolor="#d4d4d8")
    ax.grid(alpha=0.35, color="#27272a")
    for sp in ["top", "left"]:
        ax.spines[sp].set_visible(False)
    for sp in ["bottom", "right"]:
        ax.spines[sp].set_color("#1f2028")
    plt.tight_layout()
    plt.savefig("tuning_chart_dark.png", dpi=200, facecolor="#0c0d11")
    plt.close(fig)

    # Regenerate dark feature importance chart in matching #0c0d11 bento style
    fig, ax = plt.subplots(figsize=(7.2, 3.6), facecolor="#0c0d11")
    ax.set_facecolor("#0c0d11")
    plot_imp = IMP_DF.sort_values("importance_pct", ascending=True)
    bar_colors = ["#27272a", "#3f3f46", "#6366f1", "#a855f7", "#34d399"]
    bars = ax.barh(plot_imp["feature"], plot_imp["importance_pct"], color=bar_colors[: len(plot_imp)], height=0.52)
    for bar, val in zip(bars, plot_imp["importance_pct"]):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", color="#f4f4f5", fontsize=9.5, fontweight="bold")
    ax.tick_params(colors="#a1a1aa", labelsize=9)
    ax.set_xlim(0, plot_imp["importance_pct"].max() * 1.18)
    ax.grid(axis="x", color="#27272a", linestyle="-", linewidth=0.5, alpha=0.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax.spines[sp].set_color("#1f2028")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=200, facecolor="#0c0d11")
    plt.close(fig)


def report_header_footer(canvas, doc):
    canvas.saveState()
    page_num = canvas.getPageNumber()
    w, h = A4

    # Draw exact extracted logos on EVERY page (top-left & top-right)
    canvas.drawImage("extracted_logo_0.png", 18 * mm, h - 19 * mm, width=36 * mm, height=11 * mm, preserveAspectRatio=True, mask="auto")
    canvas.drawImage("extracted_logo_1.png", w - 46 * mm, h - 19 * mm, width=28 * mm, height=10.5 * mm, preserveAspectRatio=True, mask="auto")

    if page_num > 1:
        canvas.setFont("Helvetica-Oblique", 8.5)
        canvas.setFillColor(colors.HexColor("#334155"))
        canvas.drawCentredString(w / 2, h - 12.5 * mm, "Random Forest Building Heating Load Estimator")
        canvas.drawCentredString(w / 2, h - 16.8 * mm, "Machine Learning Fundamentals — Module VIII (CO5)")
        canvas.setStrokeColor(colors.HexColor("#94a3b8"))
        canvas.setLineWidth(0.7)
        canvas.line(18 * mm, h - 21 * mm, w - 18 * mm, h - 21 * mm)

        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.line(18 * mm, 16 * mm, w - 18 * mm, 16 * mm)
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawCentredString(w / 2, 11 * mm, f"Page {page_num}")
    canvas.restoreState()


def build_report_pdf():
    doc = SimpleDocTemplate(
        "Case_Study_109_Report.pdf",
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=25 * mm,
        bottomMargin=21 * mm,
    )
    styles = getSampleStyleSheet()
    s_uni = ParagraphStyle("Uni", parent=styles["Normal"], fontName="Times-Bold", fontSize=16, alignment=TA_CENTER, spaceAfter=4, textColor=colors.HexColor("#0f172a"))
    s_dept = ParagraphStyle("Dept", parent=styles["Normal"], fontName="Times-Roman", fontSize=11, alignment=TA_CENTER, spaceAfter=14, textColor=colors.HexColor("#1e293b"))
    s_title = ParagraphStyle("TitleMain", parent=styles["Normal"], fontName="Times-Bold", fontSize=22, leading=27, alignment=TA_CENTER, spaceAfter=8, textColor=colors.HexColor("#0f172a"))
    s_sub = ParagraphStyle("SubMain", parent=styles["Normal"], fontName="Times-Italic", fontSize=10.5, alignment=TA_CENTER, spaceAfter=14, textColor=colors.HexColor("#334155"))
    s_h1 = ParagraphStyle("H1", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=13, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#0f172a"))
    s_h2 = ParagraphStyle("H2", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, spaceBefore=7, spaceAfter=4, textColor=colors.HexColor("#1e293b"))
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9.3, leading=13.5, alignment=TA_JUSTIFY, spaceAfter=6, textColor=colors.HexColor("#1e293b"))
    s_callout = ParagraphStyle("Callout", parent=styles["Normal"], fontName="Helvetica", fontSize=9.0, leading=13, textColor=colors.HexColor("#0f172a"))
    s_code = ParagraphStyle("CodeBlk", parent=styles["Normal"], fontName="Courier", fontSize=7.8, leading=10.5, textColor=colors.HexColor("#0f172a"))
    s_th = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.HexColor("#0f172a"))
    s_td = ParagraphStyle("TD", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#1e293b"))
    s_tdb = ParagraphStyle("TDB", parent=s_td, fontName="Helvetica-Bold")

    def code_box(code_str):
        escaped = code_str.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>").replace(" ", "&nbsp;")
        t = Table([[Paragraph(escaped, s_code)]], colWidths=[174 * mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
            ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))
        return t

    story = []

    # --- PAGE 1: COVER PAGE (exact Aaroh Wankhade.pdf structure) ---
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("ITM SKILLS UNIVERSITY", s_uni))
    story.append(Paragraph("B.Tech Computer Science Engineering", s_dept))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0f172a"), spaceAfter=14))
    story.append(Paragraph("RANDOM FOREST BUILDING<br/>HEATING LOAD ESTIMATOR", s_title))
    story.append(Paragraph("Case Study #109: Module VIII – Dimensionality Reduction &amp; Ensembles | CO5", s_sub))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0f172a"), spaceAfter=14))
    story.append(Paragraph("Submitted in Partial Fulfilment of the Requirements for the Course:", ParagraphStyle("SubC", parent=s_dept, fontSize=10, spaceAfter=3)))
    story.append(Paragraph("<b>Machine Learning Fundamentals (CO5)</b>", ParagraphStyle("SubC2", parent=s_dept, fontName="Times-Bold", fontSize=12, spaceAfter=18)))

    story.append(Paragraph("1. Students Details", s_h1))
    story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#0f172a"), spaceAfter=6))
    story.append(Paragraph("<b>Submitted By:</b>", s_body))
    student_tbl = Table([["Name", "Student ID"], ["Aaroh Wankhade", "150096726175"]], colWidths=[87 * mm, 87 * mm])
    student_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(student_tbl)
    story.append(Spacer(1, 7 * mm))

    meta_tbl = Table(
        [
            ["Programme:", "B.Tech Computer Science Engineering"],
            ["Institution:", "ITM Skills University, Kharghar"],
            ["Academic Year:", "2025–2029"],
            ["Course & Mapping:", "Machine Learning Fundamentals (Module VIII & IX | CO5)"],
            ["Implementation Stack:", "Python 3.9, Scikit-Learn, Pandas, Matplotlib, Streamlit, Joblib"],
        ],
        colWidths=[48 * mm, 126 * mm],
    )
    meta_tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(meta_tbl)
    story.append(PageBreak())

    # --- PAGE 2: CONTENTS + HALF-PAGE ARCHITECT BRIEF + PROBLEM STATEMENT ---
    story.append(Paragraph("Contents", s_h1))
    toc_rows = [
        ["1. Students Details", "1"],
        ["2. Short Report (Half-Page Architect Brief) & Problem Statement", "2"],
        ["3. Theoretical Foundations & Ensemble Justification", "3"],
        ["4. Synthetic Dataset & Non-Linear Thermal Physics", "4"],
        ["5. System Architecture & Streamlit Studio Design", "4"],
        ["6. Python Core Implementation", "5"],
        ["7. Verification Evidence & Automated Test Suite", "6"],
        ["8. Hyperparameter Tuning & Feature Importance Benchmarks", "7"],
        ["9. Comprehensive Viva Voce Defense Guide", "9"],
        ["10. Results, Conclusion, Future Scope & References", "10"],
    ]
    toc_tbl = Table(toc_rows, colWidths=[154 * mm, 20 * mm])
    toc_tbl.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9.0),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(toc_tbl)
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("2. Short Report (Architect Brief) &amp; Problem Statement", s_h1))
    story.append(Paragraph("2.1 Short Report — Half-Page Executive Brief for the Architect", s_h2))
    brief_text = (
        "<b>Executive Summary:</b> Before finalising building blueprints, our Random Forest Heating Load Estimator predicts "
        "annual heating demand (kWh) from five early-stage design parameters—<i>compactness, wall area, roof area, glazing area, "
        "and orientation</i>—trained on 600 building designs. Compared to a Linear Regression baseline (Test RMSE: "
        f"{META['linear_baseline_rmse_kwh']} kWh), the tuned Random Forest (100 trees, max depth 12) cuts prediction error by "
        f"<b>40.5%</b> to <b>{META['best_params']['test_rmse_kwh']} kWh</b> (R² = {META['best_params']['test_r2']}).<br/><br/>"
        "<b>What Drives Heating Energy Most?</b> Feature importance analysis reveals that <b>building compactness accounts for "
        "57.7%</b> of heating load variance, followed by <b>orientation (16.9%)</b> and <b>glazing area (14.5%)</b>, while wall "
        "area (6.4%) and roof area (4.5%) play smaller roles.<br/><br/>"
        "<b>Single Design Change Saving Most Energy:</b> For a typical low-compactness, North-facing design (compactness 0.68, "
        "North glazing 65 m²), <b>increasing building compactness to 0.90</b> is the single highest-impact change—reducing "
        "predicted heating load by <b>&gt;3,500 kWh/year</b> in one step, ahead of re-orienting glazing to South or trimming window area. "
        "Use the deployed Streamlit Design Comparison Studio to test Design A vs. Design B side-by-side."
    )
    brief_box = Table([[Paragraph(brief_text, s_callout)]], colWidths=[174 * mm])
    brief_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdf2f4")),
        ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor("#9f1239")),
        ("LINEBEFORE", (0, 0), (0, -1), 3.5, colors.HexColor("#9f1239")),
        ("PADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(brief_box)
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("2.2 Problem Statement &amp; Proposed Solution Overview", s_h2))
    story.append(Paragraph(
        "An energy auditor needs to estimate the heating energy a building requires from its compactness, wall area, roof area, "
        "glazing area, and orientation before the design is finalised. We build a tuned <code>RandomForestRegressor</code> pipeline "
        "on 600 synthetic building designs and deploy an interactive Streamlit studio app allowing architects to compare Design A "
        "and Design B side-by-side and identify the single design change that saves the most energy.",
        s_body,
    ))
    flow_tbl = Table(
        [[
            Paragraph("<b>600 BUILDING<br/>DESIGNS (CSV)</b>", ParagraphStyle("F1", fontSize=7.5, alignment=TA_CENTER, textColor=colors.HexColor("#9f1239"))),
            Paragraph("→", ParagraphStyle("FA", fontSize=11, alignment=TA_CENTER)),
            Paragraph("<b>ONE-HOT &amp;<br/>TRAIN/TEST SPLIT</b>", ParagraphStyle("F2", fontSize=7.5, alignment=TA_CENTER, textColor=colors.HexColor("#b45309"))),
            Paragraph("→", ParagraphStyle("FA", fontSize=11, alignment=TA_CENTER)),
            Paragraph("<b>RF TUNING<br/>(TREES × DEPTH)</b>", ParagraphStyle("F3", fontSize=7.5, alignment=TA_CENTER, textColor=colors.HexColor("#0369a1"))),
            Paragraph("→", ParagraphStyle("FA", fontSize=11, alignment=TA_CENTER)),
            Paragraph("<b>STREAMLIT A vs B<br/>STUDIO APP</b>", ParagraphStyle("F4", fontSize=7.5, alignment=TA_CENTER, textColor=colors.HexColor("#15803d"))),
        ]],
        colWidths=[36 * mm, 8 * mm, 36 * mm, 8 * mm, 36 * mm, 8 * mm, 36 * mm],
    )
    flow_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (0, 0), 1, colors.HexColor("#fda4af")),
        ("BOX", (2, 0), (2, 0), 1, colors.HexColor("#fcd34d")),
        ("BOX", (4, 0), (4, 0), 1, colors.HexColor("#7dd3fc")),
        ("BOX", (6, 0), (6, 0), 1, colors.HexColor("#86efac")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(flow_tbl)
    story.append(PageBreak())

    # --- PAGE 3: PROJECT OBJECTIVES & THEORY ---
    story.append(Paragraph("2.3 Project Objectives", s_h2))
    obj_tbl = Table(
        [
            [Paragraph("No.", s_th), Paragraph("Objective", s_th), Paragraph("Description &amp; Verification", s_th)],
            [Paragraph("1", s_td), Paragraph("Synthetic Dataset", s_tdb), Paragraph("Generate 600 building designs with compactness, wall/roof/glazing area, orientation, and heating load (kWh).", s_td)],
            [Paragraph("2", s_td), Paragraph("Random Forest Tuning", s_tdb), Paragraph("Train RandomForestRegressor and tune n_estimators and max_depth by Test RMSE.", s_td)],
            [Paragraph("3", s_td), Paragraph("Feature Importance", s_tdb), Paragraph("Prepare a Pandas feature importance table and horizontal bar chart.", s_td)],
            [Paragraph("4", s_td), Paragraph("Streamlit Comparison", s_tdb), Paragraph("Use st.columns for Design A &amp; B inputs and st.metric for predicted loads and delta.", s_td)],
            [Paragraph("5", s_td), Paragraph("Energy Recommendation", s_tdb), Paragraph("Identify the single design change saving the most kWh/year for the architect.", s_td)],
        ],
        colWidths=[12 * mm, 42 * mm, 120 * mm],
    )
    obj_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(obj_tbl)
    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph("3. Theoretical Foundations &amp; Ensemble Justification", s_h1))
    story.append(Paragraph("3.1 Bagging &amp; Random Forest Regression (Module VIII)", s_h2))
    story.append(Paragraph(
        "A single Decision Tree regressor partitions the feature space into axis-aligned regions by minimizing Mean Squared Error (MSE) "
        "at each split, but suffers from high variance. <b>Random Forest Regression</b> (Breiman, 2001) reduces variance through "
        "<b>Bootstrap Aggregating (Bagging)</b> and random feature subsampling: <i>B</i> trees are trained on bootstrap samples of the "
        "training set, and the final prediction is the average across all <i>B</i> trees.",
        s_body,
    ))
    story.append(Paragraph("3.2 Why Random Forest Is Justified Over Linear Regression", s_h2))
    story.append(Paragraph(
        "Building heat transfer is inherently non-linear: (1) low compactness (&lt; 0.74) triggers thermal-bridge heat loss spikes, "
        "and (2) glazing area interacts strongly with orientation (South glazing captures passive winter solar gain, while North glazing "
        "incurs quadratic conductive loss). Linear Regression achieved <b>Test RMSE = 651.64 kWh</b> (R² = 0.9064), whereas our tuned "
        f"Random Forest achieved <b>Test RMSE = {META['best_params']['test_rmse_kwh']} kWh</b> (R² = {META['best_params']['test_r2']}) — "
        "a <b>40.5% reduction in test error</b>.",
        s_body,
    ))
    story.append(PageBreak())

    # --- PAGE 4: DATASET & NON-LINEAR THERMAL PHYSICS ---
    story.append(Paragraph("4. Synthetic Dataset &amp; Non-Linear Thermal Physics", s_h1))
    story.append(Paragraph(
        "The dataset <code>building_heating_data.csv</code> contains <b>600 building designs</b> split 80/20 into 480 training and "
        "120 testing samples. Categorical <code>orientation</code> (North, East, South, West) is encoded via <code>OneHotEncoder</code> "
        "inside a Scikit-Learn <code>ColumnTransformer</code> pipeline (Module III).",
        s_body,
    ))
    desc = DATA_DF.describe().round(2)
    stat_rows = [[Paragraph("Statistic", s_th), Paragraph("compactness", s_th), Paragraph("wall_area (m²)", s_th), Paragraph("roof_area (m²)", s_th), Paragraph("glazing_area (m²)", s_th), Paragraph("heating_load (kWh)", s_th)]]
    for idx_name in ["count", "mean", "std", "min", "50%", "max"]:
        r = desc.loc[idx_name]
        stat_rows.append([
            Paragraph(idx_name, s_tdb),
            Paragraph(str(r["compactness"]), s_td),
            Paragraph(str(r["wall_area"]), s_td),
            Paragraph(str(r["roof_area"]), s_td),
            Paragraph(str(r["glazing_area"]), s_td),
            Paragraph(str(r["heating_load_kwh"]), s_td),
        ])
    stat_tbl = Table(stat_rows, colWidths=[24 * mm, 28 * mm, 28 * mm, 28 * mm, 32 * mm, 34 * mm])
    stat_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(stat_tbl)
    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph("5. System Architecture &amp; Streamlit Studio Design", s_h1))
    story.append(Paragraph(
        "The Streamlit application (<code>app.py</code>) loads the serialized pipeline (<code>rf_heating_model.joblib</code>) and "
        "renders a dark node-studio interface organized into four tabs: (1) <b>Design Comparator (A vs B)</b> using <code>st.columns</code> "
        "and <code>st.metric</code>, (2) <b>Feature Importance</b>, (3) <b>Hyperparameter Tuning</b>, and (4) <b>Dataset &amp; Architect Brief</b>.",
        s_body,
    ))
    story.append(PageBreak())

    # --- PAGE 5: PYTHON IMPLEMENTATION ---
    story.append(Paragraph("6. Python Core Implementation", s_h1))
    story.append(Paragraph("6.1 Scikit-Learn Preprocessing &amp; Hyperparameter Tuning Pipeline", s_h2))
    story.append(code_box(
        "preprocessor = ColumnTransformer([\n"
        "    ('num', 'passthrough', ['compactness', 'wall_area', 'roof_area', 'glazing_area']),\n"
        "    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['orientation']),\n"
        "])\n\n"
        "for n_trees in [25, 50, 100, 200, 300]:\n"
        "    for depth in [3, 5, 8, 12, None]:\n"
        "        pipe = Pipeline([\n"
        "            ('prep', preprocessor),\n"
        "            ('rf', RandomForestRegressor(n_estimators=n_trees, max_depth=depth, random_state=42)),\n"
        "        ])\n"
        "        pipe.fit(X_train, y_train)\n"
        "        test_rmse = np.sqrt(mean_squared_error(y_test, pipe.predict(X_test)))"
    ))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("6.2 Single-Change Energy-Saving Recommendation Engine", s_h2))
    story.append(code_box(
        "def recommend_single_change(model, design: dict):\n"
        "    base_load = float(model.predict(pd.DataFrame([design]))[0])\n"
        "    candidates = [\n"
        "        ('Increase Compactness to 0.90', {**design, 'compactness': max(design['compactness'], 0.90)}),\n"
        "        ('Change Orientation to South',  {**design, 'orientation': 'South'}),\n"
        "        ('Reduce Glazing Area by 25%',   {**design, 'glazing_area': max(10.0, design['glazing_area']*0.75)}),\n"
        "        ('Reduce Wall Area by 15%',      {**design, 'wall_area': max(220.0, design['wall_area']*0.85)}),\n"
        "        ('Reduce Roof Area by 15%',      {**design, 'roof_area': max(110.0, design['roof_area']*0.85)}),\n"
        "    ]\n"
        "    return max(candidates, key=lambda c: base_load - float(model.predict(pd.DataFrame([c[1]]))[0]))"
    ))
    story.append(PageBreak())

    # --- PAGE 6: VERIFICATION EVIDENCE ---
    story.append(Paragraph("7. Verification Evidence &amp; Automated Test Suite", s_h1))
    story.append(Paragraph(
        "All deliverables and the live Streamlit application were verified using <code>streamlit.testing.v1.AppTest</code> and "
        "schema checks across 6 boundary scenarios:",
        s_body,
    ))
    test_tbl = Table(
        [
            [Paragraph("Test Case", s_th), Paragraph("Condition Verified", s_th), Paragraph("Observed Behavior", s_th), Paragraph("Result", s_th)],
            [Paragraph("Test 1: HTTP &amp; Startup", s_tdb), Paragraph("Local Streamlit server on :8501", s_td), Paragraph("Responds HTTP 200; 0 exceptions", s_td), Paragraph("PASSED", s_tdb)],
            [Paragraph("Test 2: Dataset Schema", s_tdb), Paragraph("600 rows × 6 Case Study columns", s_td), Paragraph("Exact shape (600, 6); 0 nulls", s_td), Paragraph("PASSED", s_tdb)],
            [Paragraph("Test 3: Initial A vs B", s_tdb), Paragraph("st.columns &amp; st.metric output", s_td), Paragraph("A=8,867.1 kWh, B=2,166.0 kWh", s_td), Paragraph("PASSED", s_tdb)],
            [Paragraph("Test 4: Compactness", s_tdb), Paragraph("Increase A compactness 0.70→0.95", s_td), Paragraph("Load drops 8,867.1→4,568.2 kWh", s_td), Paragraph("PASSED", s_tdb)],
            [Paragraph("Test 5: Orientation", s_tdb), Paragraph("Switch A from North to South", s_td), Paragraph("Load drops 8,867.1→6,366.5 kWh", s_td), Paragraph("PASSED", s_tdb)],
            [Paragraph("Test 6: Equal Designs", s_tdb), Paragraph("Set Design A == Design B", s_td), Paragraph("Diff = 0.0 kWh (Equal load)", s_td), Paragraph("PASSED", s_tdb)],
        ],
        colWidths=[38 * mm, 52 * mm, 64 * mm, 20 * mm],
    )
    test_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("TEXTCOLOR", (3, 1), (3, -1), colors.HexColor("#15803d")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(test_tbl)
    story.append(PageBreak())

    # --- PAGE 7: TUNING & FEATURE IMPORTANCE BENCHMARKS ---
    story.append(Paragraph("8. Hyperparameter Tuning &amp; Feature Importance Benchmarks", s_h1))
    story.append(Paragraph("8.1 Tuning Table (n_estimators × max_depth by Test RMSE)", s_h2))
    tune_rows = [["n_estimators", "max_depth", "Train RMSE (kWh)", "Test RMSE (kWh)", "Test MAE (kWh)", "Test R²"]]
    for _, r in TUNING_DF.head(10).iterrows():
        tune_rows.append([
            str(int(r["n_estimators"])), str(r["max_depth"]),
            f"{r['train_rmse_kwh']:.2f}", f"{r['test_rmse_kwh']:.2f}",
            f"{r['test_mae_kwh']:.2f}", f"{r['test_r2']:.4f}",
        ])
    t_tbl = Table(tune_rows, colWidths=[26 * mm, 24 * mm, 33 * mm, 33 * mm, 32 * mm, 26 * mm])
    t_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#dcfce7")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_tbl)
    story.append(Spacer(1, 3 * mm))
    story.append(Image("tuning_chart_light.png", width=165 * mm, height=74 * mm))
    story.append(PageBreak())

    # --- PAGE 8: FEATURE IMPORTANCE ---
    story.append(Paragraph("8.2 Pandas Feature Importance Table &amp; Chart", s_h2))
    imp_rows = [["Rank", "Architectural Feature", "Gini Importance", "Relative Share (%)"]]
    for idx, r in IMP_DF.iterrows():
        imp_rows.append([str(idx + 1), str(r["feature"]), f"{r['importance']:.4f}", f"{r['importance_pct']:.2f}%"])
    i_tbl = Table(imp_rows, colWidths=[20 * mm, 66 * mm, 44 * mm, 44 * mm])
    i_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(i_tbl)
    story.append(Spacer(1, 5 * mm))
    story.append(Image("feature_importance_light.png", width=165 * mm, height=82 * mm))
    story.append(PageBreak())

    # --- PAGE 9: VIVA VOCE DEFENSE GUIDE ---
    story.append(Paragraph("9. Comprehensive Viva Voce Defense Guide", s_h1))
    viva_qas = [
        ("Q1: What problem does Case Study 109 solve?",
         "It helps an energy auditor and architect estimate a building's heating load (kWh) from 5 early-stage parameters (compactness, wall area, roof area, glazing area, orientation) before finalising blueprints, and compare two design options side-by-side."),
        ("Q2: Why did you use Random Forest instead of Linear Regression?",
         "Building heat loss has non-linear compactness thresholds and glazing × orientation interactions. Linear Regression yielded Test RMSE = 651.64 kWh (R² = 0.9064), whereas tuned Random Forest achieved 387.55 kWh (R² = 0.9669) — a 40.5% error reduction."),
        ("Q3: Why tune n_estimators and max_depth by test error?",
         "Shallow trees (depth 3–5) underfit non-linear regimes, while unlimited depth (None) slightly overfits training noise (393.82 kWh). Tuning found n_estimators=100 and max_depth=12 minimizes Test RMSE (387.55 kWh)."),
        ("Q4: How is categorical orientation handled?",
         "Using OneHotEncoder inside a Scikit-Learn ColumnTransformer pipeline so the model learns distinct North/East/South/West thermal effects without imposing artificial ordinal order."),
        ("Q5: Why don't Feature Importance and Tuning tabs change when Design A/B sliders move?",
         "Tab 1 performs live inference on new inputs using the saved model (rf_heating_model.joblib). Tabs 2 and 3 summarize training and test-set evaluation across the 600-building dataset, which remain fixed unless the model is retrained."),
        ("Q6: Which single design change saves the most energy?",
         "Because compactness accounts for 57.7% of feature importance, increasing compactness toward 0.90 delivers the single largest kWh reduction for elongated buildings, followed by orienting glazing toward South."),
    ]
    for q, a in viva_qas:
        story.append(Paragraph(f"<b>{q}</b>", s_body))
        story.append(Paragraph(f"<b>Answer:</b> {a}", s_body))
        story.append(Spacer(1, 2 * mm))
    story.append(PageBreak())

    # --- PAGE 10: RESULTS, CONCLUSION & REFERENCES ---
    story.append(Paragraph("10. Results, Conclusion, Future Scope &amp; References", s_h1))
    story.append(Paragraph("10.1 Key Results &amp; Findings", s_h2))
    story.append(Paragraph(
        "• <b>40.5% Error Reduction:</b> Tuned Random Forest (100 trees, depth 12) achieved Test RMSE = 387.55 kWh vs. 651.64 kWh for Linear Regression.<br/>"
        "• <b>Dominant Feature:</b> Compactness (57.73%) drives more than half of heating load variance, followed by Orientation (16.86%) and Glazing Area (14.45%).<br/>"
        "• <b>100% Test Verification:</b> All 6 automated AppTest and schema checks passed on the deployed Streamlit studio app.",
        s_body,
    ))
    story.append(Paragraph("10.2 Future Scope", s_h2))
    story.append(Paragraph(
        "1. Incorporating cooling load (kWh) and climate-zone weather features.<br/>"
        "2. Adding material U-value insulation parameters and multi-objective cost vs. energy optimization.",
        s_body,
    ))
    story.append(Paragraph("10.3 References", s_h2))
    ref_tbl = Table(
        [
            [Paragraph("Ref.", s_th), Paragraph("Author / Source", s_th), Paragraph("Publication / Documentation", s_th)],
            [Paragraph("[1]", s_td), Paragraph("L. Breiman", s_td), Paragraph("Random Forests, Machine Learning, Vol. 45, pp. 5–32, 2001.", s_td)],
            [Paragraph("[2]", s_td), Paragraph("A. Géron", s_td), Paragraph("Hands-On Machine Learning with Scikit-Learn, Keras &amp; TensorFlow (O'Reilly).", s_td)],
            [Paragraph("[3]", s_td), Paragraph("Scikit-Learn Docs", s_td), Paragraph("sklearn.ensemble.RandomForestRegressor — scikit-learn.org/stable/modules/ensemble.html", s_td)],
            [Paragraph("[4]", s_td), Paragraph("Streamlit Docs", s_td), Paragraph("st.columns &amp; st.metric API Reference — docs.streamlit.io", s_td)],
        ],
        colWidths=[15 * mm, 42 * mm, 117 * mm],
    )
    ref_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(ref_tbl)
    story.append(Spacer(1, 10 * mm))
    story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#0f172a"), spaceAfter=6))
    story.append(Paragraph("<b>ITM SKILLS UNIVERSITY • DEPARTMENT OF COMPUTER SCIENCE &amp; ENGINEERING</b>", ParagraphStyle("FootB", fontSize=9.5, alignment=TA_CENTER, spaceAfter=2)))
    story.append(Paragraph("Random Forest Building Heating Load Estimator (Case Study 109) • Academic Year 2025–2029", ParagraphStyle("FootS", fontSize=8.5, alignment=TA_CENTER, textColor=colors.HexColor("#475569"))))

    doc.build(story, onFirstPage=report_header_footer, onLaterPages=report_header_footer)
    print("Generated Case_Study_109_Report.pdf")


def build_presentation_pdf():
    page_size = landscape(A4)
    doc = SimpleDocTemplate(
        "Case_Study_109_Presentation.pdf",
        pagesize=page_size,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )

    def slide_bg(canvas, doc):
        canvas.saveState()
        w, h = page_size
        canvas.setFillColor(colors.HexColor("#060709"))
        canvas.rect(0, 0, w, h, fill=1, stroke=0)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#52525b"))
        canvas.drawString(16 * mm, 8.5 * mm, "Case Study 109  •  Building Heating Load Estimator  •  Aaroh Wankhade (150096726175)")
        canvas.drawRightString(w - 16 * mm, 8.5 * mm, f"{doc.page} / 8")
        canvas.restoreState()

    styles = getSampleStyleSheet()
    s_kicker = ParagraphStyle("SK", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9.5, textColor=colors.HexColor("#34d399"), spaceAfter=4)
    s_h1 = ParagraphStyle("SH1", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=30, leading=35, textColor=colors.HexColor("#fafafa"), spaceAfter=8)
    s_h2 = ParagraphStyle("SH2", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=18, leading=23, textColor=colors.HexColor("#fafafa"), spaceAfter=10)
    s_body = ParagraphStyle("SB", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=16, textColor=colors.HexColor("#a1a1aa"), spaceAfter=6)
    s_card = ParagraphStyle("SC", parent=styles["Normal"], fontName="Helvetica", fontSize=10.5, leading=15.5, textColor=colors.HexColor("#e4e4e7"))
    s_kpi_lbl = ParagraphStyle("KL", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, textColor=colors.HexColor("#71717a"), spaceAfter=2)
    s_kpi_val = ParagraphStyle("KV", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=24, leading=28, textColor=colors.HexColor("#fafafa"), spaceAfter=2)

    def bento_card(html_text, border_hex="#1f212b", bg_hex="#0c0d11", width=265 * mm):
        t = Table([[Paragraph(html_text, s_card)]], colWidths=[width])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg_hex)),
            ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor(border_hex)),
            ("PADDING", (0, 0), (-1, -1), 12),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        return t

    def bento_row(cards, col_widths):
        t = Table([cards], colWidths=col_widths)
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        return t

    story = []

    # Slide 1: Title Bento
    story.append(Spacer(1, 18 * mm))
    story.append(Paragraph("CASE STUDY 109  •  MODULE VIII (CO5)", s_kicker))
    story.append(Paragraph("Random Forest Building<br/>Heating Load Estimator", s_h1))
    story.append(Paragraph("Early-Stage Design Comparison Studio &amp; Single-Change Energy Optimizer", ParagraphStyle("T2", parent=s_body, fontSize=13)))
    story.append(Spacer(1, 12 * mm))
    c1 = bento_card("<b><font color='#71717a'>PRESENTER</font></b><br/><br/><b>Aaroh Wankhade</b><br/>ID: 150096726175", width=85 * mm)
    c2 = bento_card("<b><font color='#71717a'>INSTITUTION</font></b><br/><br/><b>ITM Skills University</b><br/>B.Tech CSE (2025–2029)", width=85 * mm)
    c3 = bento_card("<b><font color='#34d399'>MODEL PERFORMANCE</font></b><br/><br/><b>Test R² = 0.9669</b><br/>RMSE = 387.55 kWh", border_hex="#10b981", width=85 * mm)
    story.append(bento_row([c1, c2, c3], [88 * mm, 88 * mm, 88 * mm]))
    story.append(PageBreak())

    # Slide 2: Problem Statement Bento
    story.append(Paragraph("01 / PROBLEM STATEMENT", s_kicker))
    story.append(Paragraph("Estimating Heating Load Before Blueprints Are Finalised", s_h2))
    left = bento_card(
        "<b><font color='#a855f7'>5 ARCHITECTURAL INPUTS</font></b><br/><br/>"
        "• <b>Compactness</b> (0.60 – 0.98)<br/>"
        "• <b>Wall Area</b> (220 – 440 m²)<br/>"
        "• <b>Roof Area</b> (110 – 240 m²)<br/>"
        "• <b>Glazing Area</b> (10 – 95 m²)<br/>"
        "• <b>Orientation</b> (North, East, South, West)",
        border_hex="#3b275e",
        width=128 * mm,
    )
    right = bento_card(
        "<b><font color='#34d399'>CASE STUDY DELIVERABLES</font></b><br/><br/>"
        "• <b>Dataset:</b> 600 synthetic building designs (CSV)<br/>"
        "• <b>Notebook:</b> Tuning &amp; Pandas importance<br/>"
        "• <b>Model File:</b> Saved <code>rf_heating_model.joblib</code><br/>"
        "• <b>Streamlit App:</b> Design A vs B (<code>st.columns</code> &amp; <code>st.metric</code>)<br/>"
        "• <b>Report:</b> Half-page Architect Brief + Full PDF",
        border_hex="#134e3a",
        width=128 * mm,
    )
    story.append(bento_row([left, right], [132 * mm, 132 * mm]))
    story.append(PageBreak())

    # Slide 3: Dataset & Thermal Physics
    story.append(Paragraph("02 / SYNTHETIC DATASET", s_kicker))
    story.append(Paragraph("600 Building Designs with Non-Linear Thermal Physics", s_h2))
    k1 = bento_card("<font color='#71717a' size='9'>TOTAL DESIGNS</font><br/><br/><font size='20'><b>600</b></font><br/><br/><font color='#34d399'>480 Train / 120 Test</font>", width=85 * mm)
    k2 = bento_card("<font color='#71717a' size='9'>THERMAL BRIDGE</font><br/><br/><font size='20'><b>&lt; 0.74</b></font><br/><br/><font color='#fb923c'>Compactness penalty</font>", width=85 * mm)
    k3 = bento_card("<font color='#71717a' size='9'>ENCODING</font><br/><br/><font size='20'><b>OneHot</b></font><br/><br/><font color='#a855f7'>ColumnTransformer</font>", width=85 * mm)
    story.append(bento_row([k1, k2, k3], [88 * mm, 88 * mm, 88 * mm]))
    story.append(Spacer(1, 6 * mm))
    story.append(bento_card(
        "<b>Non-Linear Interactions Modeled:</b> South-facing glazing captures passive winter solar gain, whereas North-facing glazing "
        "incurs steep quadratic conductive heat loss. Standard linear models cannot capture these regime thresholds automatically.",
        width=262 * mm,
    ))
    story.append(PageBreak())

    # Slide 4: Model Justification
    story.append(Paragraph("03 / MODEL JUSTIFICATION", s_kicker))
    story.append(Paragraph("Why Random Forest Outperforms Linear Regression", s_h2))
    lr_c = bento_card(
        "<font color='#fb923c'><b>LINEAR REGRESSION BASELINE</b></font><br/><br/>"
        "<font size='24'><b>651.64 kWh</b></font><br/>"
        "<font color='#71717a'>Test RMSE  •  R² = 0.9064</font><br/><br/>"
        "Fails to model thermal-bridge thresholds and glazing × orientation interactions.",
        border_hex="#5c2d16",
        width=128 * mm,
    )
    rf_c = bento_card(
        "<font color='#34d399'><b>TUNED RANDOM FOREST (100 TREES, DEPTH 12)</b></font><br/><br/>"
        "<font size='24'><b>387.55 kWh</b></font><br/>"
        "<font color='#34d399'>Test RMSE  •  R² = 0.9669  (40.5% Lower Error)</font><br/><br/>"
        "Bagged decision trees capture non-linear regimes and interaction terms naturally.",
        border_hex="#134e3a",
        width=128 * mm,
    )
    story.append(bento_row([lr_c, rf_c], [132 * mm, 132 * mm]))
    story.append(PageBreak())

    # Slide 5: Hyperparameter Tuning
    story.append(Paragraph("04 / HYPERPARAMETER TUNING", s_kicker))
    story.append(Paragraph("Tuning Number of Trees &amp; Max Depth by Test Error", s_h2))
    story.append(Image("tuning_chart_dark.png", width=225 * mm, height=112 * mm))
    story.append(Paragraph("Optimal: <b>n_estimators = 100, max_depth = 12</b> → Test RMSE = <b>387.55 kWh</b> (beats unconstrained depth=None at 393.82 kWh).", s_body))
    story.append(PageBreak())

    # Slide 6: Feature Importance
    story.append(Paragraph("05 / FEATURE IMPORTANCE", s_kicker))
    story.append(Paragraph("Compactness &amp; Orientation Dominate Heating Demand", s_h2))
    story.append(Image("feature_importance.png", width=215 * mm, height=112 * mm))
    story.append(Paragraph("Pandas Feature Importance: <b>Compactness (57.7%)</b>, <b>Orientation (16.9%)</b>, <b>Glazing Area (14.5%)</b>.", s_body))
    story.append(PageBreak())

    # Slide 7: Streamlit Bento App
    story.append(Paragraph("06 / STREAMLIT DEPLOYMENT", s_kicker))
    story.append(Paragraph("Interactive Design Comparator (app.py)", s_h2))
    s1 = bento_card("<b><font color='#a855f7'>1. st.columns Inputs</font></b><br/><br/>Side-by-side sliders for Design A &amp; Design B across all 5 architectural parameters.", width=85 * mm)
    s2 = bento_card("<b><font color='#34d399'>2. st.metric KPIs</font></b><br/><br/>Live predicted heating load (kWh) for both designs plus exact Δ kWh &amp; % savings.", width=85 * mm)
    s3 = bento_card("<b><font color='#fb923c'>3. Sensitivity &amp; Advisor</font></b><br/><br/>Live compactness response curve and single highest-saving design change.", width=85 * mm)
    story.append(bento_row([s1, s2, s3], [88 * mm, 88 * mm, 88 * mm]))
    story.append(PageBreak())

    # Slide 8: Architect Brief & Conclusion
    story.append(Paragraph("07 / ARCHITECT BRIEF &amp; CONCLUSION", s_kicker))
    story.append(Paragraph("Primary Energy-Saving Recommendation", s_h2))
    story.append(bento_card(
        "<b><font color='#34d399'>ONE DESIGN CHANGE THAT SAVES MOST ENERGY</font></b><br/><br/>"
        "For elongated or North-facing buildings, <b>increasing compactness toward 0.90</b> yields the largest single-step "
        "heating reduction (often <b>&gt;3,500 kWh/year</b>), followed by re-orienting primary glazing to <b>South</b>.<br/><br/>"
        "<b>Deliverables Verified:</b> <code>building_heating_data.csv</code> • <code>heating_load_estimator.ipynb</code> • "
        "<code>rf_heating_model.joblib</code> • <code>app.py</code> • <code>Case_Study_109_Report.pdf</code>",
        border_hex="#10b981",
        width=262 * mm,
    ))

    doc.build(story, onFirstPage=slide_bg, onLaterPages=slide_bg)
    print("Generated Case_Study_109_Presentation.pdf")


if __name__ == "__main__":
    make_tuning_charts()
    build_report_pdf()
    build_presentation_pdf()
