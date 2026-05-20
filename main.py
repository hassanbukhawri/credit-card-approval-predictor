"""
main.py
=======
Entry point for the Credit Card Approval Predictor.

Run:
    python main.py
"""

import sys
from data_loader import load_data
from models import train_all
from evaluation import evaluate_all
from ui import build_app


def main():
    print("\n  Credit Card Approval Predictor — starting up …\n")

    # ── Step 1: Load & preprocess data ───────────────────────────────────
    print("  Loading and preprocessing data …")
    data = load_data()
    print(f"   Features: {data['feature_names']}\n")

    # ── Step 2: Train all models with GridSearchCV ────────────────────────
    print("   Training models with GridSearchCV …")
    trained = train_all(data["X_train"], data["y_train"])

    # ── Step 3: Evaluate on test set ──────────────────────────────────────
    print("\n  Evaluating on test set …")
    metrics = evaluate_all(trained, data["X_test"], data["y_test"])
    for name, m in metrics.items():
        print(f"   {name:22s} Acc={m['Accuracy']:.4f}  "
              f"F1={m['F1']:.4f}  AUC={m['ROC-AUC']:.4f}")

    # ── Step 4: Launch Gradio ─────────────────────────────────────────────
    print("\n  Launching Gradio app …")
    app = build_app(trained, data, metrics)
    app.launch(share=False, inbrowser=True)


if __name__ == "__main__":
    main()
