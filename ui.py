"""
ui.py
=====
Gradio interface — all layout, tabs, and callbacks.
Tabs:
  1. Pipeline Viewer  — visual step-by-step data pipeline
  2. Client Profile   — applicant form + approval gauge per model
  3. Model Metrics    — Accuracy, Precision, Recall, F1, ROC-AUC
  4. ROC & Confusion  — ROC curves + confusion matrices
  5. Dataset Info
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import gradio as gr

from data_loader import encode_input, CATEGORICAL_COLS, NUMERIC_COLS
from models import predict_proba_all, predict_all, MODEL_COLORS
from evaluation import (
    make_metrics_html, make_confusion_matrix_chart,
    make_roc_chart, make_metrics_bar_chart,
)


# ─────────────────────────────────────────────
# Pipeline Viewer chart
# ─────────────────────────────────────────────
PIPELINE_STEPS = [
    (" Download",      "Fetch raw data\nfrom UCI repo"),
    (" Missing Values","Median/mode\nimputation"),
    (" Encoding",      "LabelEncoder\non categoricals"),
    (" Scaling",       "StandardScaler\nmean=0, std=1"),
    (" SMOTE",         "Oversample\nminority class"),
    (" GridSearchCV",  "Hyperparameter\ntuning (CV=5)"),
    (" Prediction",    "Approval\nverdict"),
]

def make_pipeline_chart(active_step: int = 7) -> plt.Figure:
    """Render horizontal pipeline diagram with completed steps highlighted."""
    n   = len(PIPELINE_STEPS)
    fig, ax = plt.subplots(figsize=(14, 3.2))
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-1, 1.5)
    ax.axis("off")
    fig.patch.set_facecolor("#f8f9fa")

    for i, (title, desc) in enumerate(PIPELINE_STEPS):
        done  = i < active_step
        color = "#2ecc71" if done else "#bdc3c7"
        edge  = "#27ae60" if done else "#95a5a6"
        tc    = "white"   if done else "#555"

        # Box
        box = mpatches.FancyBboxPatch(
            (i - 0.42, -0.35), 0.84, 0.9,
            boxstyle="round,pad=0.05",
            facecolor=color, edgecolor=edge, linewidth=2, zorder=3
        )
        ax.add_patch(box)
        ax.text(i, 0.1,  title, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=tc, zorder=4)
        ax.text(i, -0.15, desc, ha="center", va="center",
                fontsize=7, color=tc, zorder=4)

        # Arrow between steps
        if i < n - 1:
            ax.annotate("", xy=(i + 0.5, 0.1), xytext=(i + 0.42, 0.1),
                        arrowprops=dict(arrowstyle="->", color="#7f8c8d", lw=1.5))

    ax.set_title("Data Pipeline", fontsize=13, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# Approval gauge chart
# ─────────────────────────────────────────────
def make_gauge_chart(probas: dict) -> plt.Figure:
    """Semicircular gauge for each model's approval probability."""
    n   = len(probas)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.5))
    fig.suptitle("Approval Probability by Model", fontsize=13, fontweight="bold")

    if n == 1:
        axes = [axes]

    for ax, (name, prob) in zip(axes, probas.items()):
        color  = MODEL_COLORS[name]
        verdict_color = "#27ae60" if prob >= 0.5 else "#e74c3c"
        verdict       = " APPROVED" if prob >= 0.5 else " REJECTED"

        # Draw background arc
        theta_bg = np.linspace(np.pi, 0, 100)
        ax.plot(np.cos(theta_bg), np.sin(theta_bg), color="#ecf0f1", linewidth=16,
                solid_capstyle="round")

        # Draw filled arc proportional to probability
        theta_fill = np.linspace(np.pi, np.pi - prob * np.pi, 100)
        ax.plot(np.cos(theta_fill), np.sin(theta_fill), color=color, linewidth=16,
                solid_capstyle="round")

        # Needle
        angle  = np.pi - prob * np.pi
        ax.annotate("", xy=(0.6 * np.cos(angle), 0.6 * np.sin(angle)),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#2c3e50",
                                    lw=2, mutation_scale=15))

        # Labels
        ax.text(0, -0.15, f"{prob:.1%}", ha="center", fontsize=16, fontweight="bold")
        ax.text(0, -0.42, verdict, ha="center", fontsize=10,
                fontweight="bold", color=verdict_color)
        ax.text(0, -0.65, name, ha="center", fontsize=8.5, color="#555")
        ax.text(-1.05, -0.1, "0%",  fontsize=8, color="#888")
        ax.text( 0.85, -0.1, "100%", fontsize=8, color="#888")

        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-0.8, 1.1)
        ax.set_aspect("equal")
        ax.axis("off")

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# Prediction result HTML
# ─────────────────────────────────────────────
def make_prediction_html(probas: dict, preds: dict) -> str:
    rows = ""
    for name, prob in probas.items():
        pred    = preds[name]
        color   = MODEL_COLORS[name]
        verdict = " Approved" if pred == 1 else " Rejected"
        bar_w   = int(prob * 100)
        bar_col = "#27ae60" if pred == 1 else "#e74c3c"
        rows += (
            f"<tr>"
            f"<td style='padding:8px 14px;font-weight:600;color:{color}'>{name}</td>"
            f"<td style='padding:8px 14px;text-align:center'><b>{verdict}</b></td>"
            f"<td style='padding:8px 14px'>"
            f"  <div style='background:#ecf0f1;border-radius:4px;height:18px;width:200px'>"
            f"    <div style='background:{bar_col};width:{bar_w}%;height:100%;border-radius:4px'></div>"
            f"  </div>"
            f"  <span style='font-size:12px'>{prob:.1%}</span>"
            f"</td>"
            f"</tr>"
        )
    return (
        "<table style='border-collapse:collapse;width:100%;font-size:14px'>"
        "<thead><tr style='background:#f0f0f0'>"
        "<th style='padding:8px 14px;text-align:left'>Model</th>"
        "<th style='padding:8px 14px'>Verdict</th>"
        "<th style='padding:8px 14px'>Approval Probability</th>"
        "</tr></thead><tbody>" + rows + "</tbody></table>"
    )


# ─────────────────────────────────────────────
# Build Gradio App
# ─────────────────────────────────────────────
def build_app(trained: dict, data: dict, metrics: dict) -> gr.Blocks:

    encoders     = data["encoders"]
    scaler       = data["scaler"]
    feature_names= data["feature_names"]
    df_raw       = data["df_raw"]
    pipeline_log = data["pipeline_log"]
    y_test       = data["y_test"]

    # Pre-render static charts
    pipeline_fig    = make_pipeline_chart(active_step=7)
    metrics_bar_fig = make_metrics_bar_chart(metrics)
    roc_fig         = make_roc_chart(metrics, y_test)
    cm_fig          = make_confusion_matrix_chart(metrics, y_test)

    # ── Pipeline log HTML ──────────────────────────────────────────────
    def pipeline_log_html():
        rows = ""
        for step, msg in pipeline_log:
            icon = "✅" if "✅" in msg else "🔄"
            rows += (
                f"<tr>"
                f"<td style='padding:5px 12px;font-weight:600;color:#2c3e50'>{step}</td>"
                f"<td style='padding:5px 12px;color:#555'>{msg}</td>"
                f"</tr>"
            )
        return (
            "<table style='border-collapse:collapse;width:100%;font-size:13px'>"
            "<thead><tr style='background:#f0f0f0'>"
            "<th style='padding:7px 12px;text-align:left'>Step</th>"
            "<th style='padding:7px 12px;text-align:left'>Log</th>"
            "</tr></thead><tbody>" + rows + "</tbody></table>"
        )

    # ── Best params HTML ───────────────────────────────────────────────
    def best_params_html():
        rows = ""
        for name, info in trained.items():
            color = MODEL_COLORS[name]
            params = ", ".join(f"{k}={v}" for k, v in info["best_params"].items())
            rows += (
                f"<tr>"
                f"<td style='padding:6px 12px;font-weight:600;color:{color}'>{name}</td>"
                f"<td style='padding:6px 12px;font-size:12px'>{params}</td>"
                f"<td style='padding:6px 12px;text-align:center'>{info['best_cv_f1']}</td>"
                f"</tr>"
            )
        return (
            "<table style='border-collapse:collapse;width:100%;font-size:13px'>"
            "<thead><tr style='background:#f0f0f0'>"
            "<th style='padding:7px 12px;text-align:left'>Model</th>"
            "<th style='padding:7px 12px'>Best Parameters</th>"
            "<th style='padding:7px 12px'>CV F1</th>"
            "</tr></thead><tbody>" + rows + "</tbody></table>"
        )

    # ── Encoder options ────────────────────────────────────────────────
    gender_opts  = list(encoders["Gender"].classes_)
    married_opts = list(encoders["Married"].classes_)
    bank_opts    = list(encoders["BankCustomer"].classes_)
    edu_opts     = list(encoders["EducationLevel"].classes_)
    eth_opts     = list(encoders["Ethnicity"].classes_)
    prior_opts   = list(encoders["PriorDefault"].classes_)
    emp_opts     = list(encoders["Employed"].classes_)
    dl_opts      = list(encoders["DriversLicense"].classes_)
    cit_opts     = list(encoders["Citizen"].classes_)

    # ── Prediction callback ────────────────────────────────────────────
    def run_prediction(gender, age, debt, married, bank_customer,
                       edu_level, ethnicity, years_employed,
                       prior_default, employed, credit_score,
                       drivers_license, citizen, income):

        raw = {
            "Gender": gender, "Age": age, "Debt": debt,
            "Married": married, "BankCustomer": bank_customer,
            "EducationLevel": edu_level, "Ethnicity": ethnicity,
            "YearsEmployed": years_employed, "PriorDefault": prior_default,
            "Employed": employed, "CreditScore": credit_score,
            "DriversLicense": drivers_license, "Citizen": citizen,
            "Income": income,
        }
        X      = encode_input(raw, encoders, scaler, feature_names)
        probas = predict_proba_all(trained, X)
        preds  = predict_all(trained, X)

        gauge_fig = make_gauge_chart(probas)
        html      = make_prediction_html(probas, preds)
        return gauge_fig, html

    # ── Layout ─────────────────────────────────────────────────────────
    with gr.Blocks(title=" Credit Card Approval Predictor", theme=gr.themes.Soft()) as app:

        gr.Markdown(
            """
            #  Credit Card Approval Predictor
            **4 ML models with GridSearchCV tuning** predict whether a credit card application
            will be approved or rejected. Built on the UCI Credit Screening dataset.
            """
        )

        # ── Tab 1: Pipeline Viewer ─────────────────────────────────────
        with gr.Tab(" Pipeline Viewer"):
            gr.Markdown("### End-to-end data pipeline — all steps completed ")
            gr.Plot(value=pipeline_fig)
            gr.Markdown("### Step-by-step Log")
            gr.HTML(pipeline_log_html())
            gr.Markdown("### Best Hyperparameters Found by GridSearchCV")
            gr.HTML(best_params_html())

        # ── Tab 2: Client Profile ──────────────────────────────────────
        with gr.Tab("👤 Client Profile"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Applicant Details")
                    gender          = gr.Radio(gender_opts, value=gender_opts[0],  label="Gender")
                    age             = gr.Slider(18, 80,  value=35, step=1,         label="Age")
                    debt            = gr.Slider(0.0, 30.0, value=2.0, step=0.1,   label="Debt")
                    married         = gr.Radio(married_opts, value=married_opts[0],label="Married")
                    bank_customer   = gr.Radio(bank_opts, value=bank_opts[0],      label="Bank Customer")
                    edu_level       = gr.Dropdown(edu_opts, value=edu_opts[0],     label="Education Level")
                    ethnicity       = gr.Dropdown(eth_opts, value=eth_opts[0],     label="Ethnicity")
                    years_employed  = gr.Slider(0.0, 30.0, value=3.0, step=0.5,   label="Years Employed")
                    prior_default   = gr.Radio(prior_opts, value=prior_opts[0],    label="Prior Default")
                    employed        = gr.Radio(emp_opts, value=emp_opts[0],        label="Currently Employed")
                    credit_score    = gr.Slider(0, 67, value=5, step=1,           label="Credit Score")
                    drivers_license = gr.Radio(dl_opts, value=dl_opts[0],         label="Drivers License")
                    citizen         = gr.Dropdown(cit_opts, value=cit_opts[0],    label="Citizen Status")
                    income          = gr.Slider(0, 100000, value=5000, step=100,  label="Income")
                    predict_btn     = gr.Button("🔍 Predict Approval", variant="primary")

                with gr.Column(scale=2):
                    gr.Markdown("### Approval Results")
                    result_html  = gr.HTML()
                    gauge_chart  = gr.Plot()

            predict_btn.click(
                fn=run_prediction,
                inputs=[gender, age, debt, married, bank_customer, edu_level,
                        ethnicity, years_employed, prior_default, employed,
                        credit_score, drivers_license, citizen, income],
                outputs=[gauge_chart, result_html],
            )

        # ── Tab 3: Model Metrics ───────────────────────────────────────
        with gr.Tab(" Model Metrics"):
            gr.Markdown(
                """
                ### Evaluation on 20% hold-out test set
                - **Accuracy**: Overall correct predictions
                - **Precision**: Of predicted approvals, how many were correct
                - **Recall**: Of actual approvals, how many were caught
                - **F1**: Harmonic mean of Precision and Recall
                - **ROC-AUC**: Ranking quality across all thresholds
                """
            )
            gr.HTML(make_metrics_html(metrics))
            gr.Plot(value=metrics_bar_fig)

        # ── Tab 4: ROC & Confusion ─────────────────────────────────────
        with gr.Tab(" ROC & Confusion"):
            gr.Markdown("### ROC Curves")
            gr.Plot(value=roc_fig)
            gr.Markdown("### Confusion Matrices")
            gr.Plot(value=cm_fig)

        # ── Tab 5: Dataset Info ────────────────────────────────────────
        with gr.Tab(" Dataset Info"):
            gr.Markdown(
                f"""
                ### UCI Credit Card Approval Dataset
                | Property | Value |
                |---|---|
                | Source | [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Credit+Approval) |
                | Rows | {len(df_raw):,} applications |
                | Features | 15 (9 categorical, 6 numeric) |
                | Target | `ApprovalStatus` — + (approved) / − (rejected) |
                | Class imbalance handling | SMOTE oversampling on training set |
                | Train / Test split | 80% / 20% stratified |

                ### Features
                | Feature | Type | Description |
                |---|---|---|
                | Gender | Categorical | Applicant gender |
                | Age | Numeric | Applicant age |
                | Debt | Numeric | Outstanding debt |
                | Married | Categorical | Marital status |
                | BankCustomer | Categorical | Existing bank customer |
                | EducationLevel | Categorical | Level of education |
                | Ethnicity | Categorical | Ethnic background |
                | YearsEmployed | Numeric | Years in current employment |
                | PriorDefault | Categorical | Prior loan default history |
                | Employed | Categorical | Currently employed |
                | CreditScore | Numeric | Credit score |
                | DriversLicense | Categorical | Has a drivers license |
                | Citizen | Categorical | Citizenship status |
                | Income | Numeric | Annual income |

                > Note: Feature names are anonymized in the original UCI dataset.
                > Descriptive names above are inferred from domain knowledge.
                """
            )

    return app
