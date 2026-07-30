# run_analysis.py

import json
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

from torch.utils.data import DataLoader

# ============================================================
# Configuration
# ============================================================

class Config:
    seed = 42

    data_dir = "data"
    output_dir = "outputs"

    models_dir = "outputs/models"
    reports_dir = "outputs/reports"
    plots_dir = "outputs/plots"

    batch_size = 32
    num_workers = 2

    device = "cuda" if torch.cuda.is_available() else "cpu"

    best_model_path = "outputs/models/fold_1_best.pth"

    class_names = None

    noise_levels = [0.0, 0.01, 0.03, 0.05, 0.10]

# ============================================================
# Utility
# ============================================================

def prepare_directories(cfg):
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.models_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.reports_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.plots_dir).mkdir(parents=True, exist_ok=True)

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)

# ============================================================
# TODO: Replace with actual project components
# ============================================================

def build_test_dataset(cfg):
    """
    TODO:
    این تابع را به دیتاست تست یا کل دیتاست ارزیابی پروژه وصل کنید.

    خروجی:
        dataset
        labels
        class_names
    """

    raise NotImplementedError(
        "Please connect build_test_dataset() to your actual dataset."
    )

def build_model(cfg):
    """
    TODO:
    این تابع باید همان مدل اصلی پروژه را بسازد.
    """

    raise NotImplementedError(
        "Please connect build_model() to your actual model class."
    )

def apply_noise_to_inputs(inputs, noise_level):
    """
    برای داده‌های صوتی/تصویری/ویژگی، نویز گاوسی ساده اضافه می‌کند.
    اگر pipeline شما نوع خاصی از نویز دارد، این تابع را جایگزین کنید.
    """

    if noise_level == 0:
        return inputs

    noise = torch.randn_like(inputs) * noise_level
    return inputs + noise

# ============================================================
# Loading model
# ============================================================

def load_trained_model(cfg):
    model = build_model(cfg).to(cfg.device)

    checkpoint = torch.load(cfg.best_model_path, map_location=cfg.device)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model

# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def predict(model, dataloader, device, noise_level=0.0):
    all_preds = []
    all_targets = []
    all_probs = []

    for batch in dataloader:
        inputs, targets = batch

        inputs = inputs.to(device)
        targets = targets.to(device)

        if noise_level > 0:
            inputs = apply_noise_to_inputs(inputs, noise_level)

        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(targets.detach().cpu().numpy())
        all_probs.extend(probs.detach().cpu().numpy())

    return (
        np.array(all_targets),
        np.array(all_preds),
        np.array(all_probs)
    )

def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

def save_classification_report(y_true, y_pred, class_names, cfg):
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names if class_names is not None else None,
        zero_division=0
    )

    report_path = Path(cfg.reports_dir) / "classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names if class_names is not None else None,
        zero_division=0,
        output_dict=True
    )

    report_json_path = Path(cfg.reports_dir) / "classification_report.json"
    save_json(report_dict, report_json_path)

    print("\nClassification Report:")
    print(report_text)

def plot_confusion_matrix(y_true, y_pred, class_names, cfg):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names if class_names is not None else "auto",
        yticklabels=class_names if class_names is not None else "auto"
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()

    path = Path(cfg.plots_dir) / "confusion_matrix.png"
    plt.savefig(path, dpi=300)
    plt.close()

def save_error_analysis(y_true, y_pred, probs, cfg):
    errors = []

    for idx, (true_label, pred_label, prob_vector) in enumerate(zip(y_true, y_pred, probs)):
        if true_label != pred_label:
            errors.append({
                "sample_index": idx,
                "true_label": int(true_label),
                "predicted_label": int(pred_label),
                "confidence": float(np.max(prob_vector)),
                "true_class_probability": float(prob_vector[true_label])
            })

    df = pd.DataFrame(errors)
    path = Path(cfg.reports_dir) / "error_analysis.csv"
    df.to_csv(path, index=False)

    print(f"\nNumber of misclassified samples: {len(errors)}")

# ============================================================
# Noise robustness
# ============================================================

def run_noise_robustness(model, dataloader, cfg):
    rows = []

    for noise_level in cfg.noise_levels:
        y_true, y_pred, _ = predict(
            model=model,
            dataloader=dataloader,
            device=cfg.device,
            noise_level=noise_level
        )

        metrics = compute_metrics(y_true, y_pred)
        metrics["noise_level"] = noise_level

        rows.append(metrics)

        print(
            f"Noise: {noise_level:.3f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"F1: {metrics['f1_macro']:.4f}"
        )

    df = pd.DataFrame(rows)

    csv_path = Path(cfg.reports_dir) / "noise_robustness.csv"
    df.to_csv(csv_path, index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(df["noise_level"], df["accuracy"], marker="o", label="Accuracy")
    plt.plot(df["noise_level"], df["f1_macro"], marker="s", label="Macro F1")
    plt.xlabel("Noise Level")
    plt.ylabel("Score")
    plt.title("Noise Robustness")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plot_path = Path(cfg.plots_dir) / "noise_robustness.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    return df

# ============================================================
# Ablation study
# ============================================================

def run_ablation_study(cfg):
    """
    این بخش وابسته به ساختار دقیق مدل شماست.

    پیشنهاد:
    چند نسخه از مدل یا preprocessing را ارزیابی کنید، مثلاً:
        - full model
        - without attention
        - without augmentation
        - without normalization
        - shallow version

    در این قالب، فقط ساختار ذخیره‌سازی نتایج آماده شده است.
    """

    ablation_rows = []

    # TODO:
    # این بخش را با نسخه‌های واقعی مدل خودتان پر کنید.

    # مثال فرضی:
    # ablation_rows.append({
    #     "variant": "Full model",
    #     "accuracy": 0.95,
    #     "f1_macro": 0.94,
    #     "description": "Complete proposed model"
    # })

    if len(ablation_rows) == 0:
        print(
            "\nAblation study skipped. "
            "Please define model variants inside run_ablation_study()."
        )
        return None

    df = pd.DataFrame(ablation_rows)

    csv_path = Path(cfg.reports_dir) / "ablation_results.csv"
    df.to_csv(csv_path, index=False)

    plt.figure(figsize=(10, 5))
    plt.bar(df["variant"], df["f1_macro"])
    plt.ylabel("Macro F1")
    plt.title("Ablation Study")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plot_path = Path(cfg.plots_dir) / "ablation_study.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    return df

# ============================================================
# Main
# ============================================================

def main():
    cfg = Config()
    prepare_directories(cfg)

    dataset, labels, class_names = build_test_dataset(cfg)
    cfg.class_names = class_names

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )

    model = load_trained_model(cfg)

    y_true, y_pred, probs = predict(
        model=model,
        dataloader=dataloader,
        device=cfg.device,
        noise_level=0.0
    )

    metrics = compute_metrics(y_true, y_pred)

    metrics_path = Path(cfg.reports_dir) / "final_metrics.json"
    save_json(metrics, metrics_path)

    print("\nFinal Evaluation Metrics:")
    print(json.dumps(metrics, indent=4))

    save_classification_report(y_true, y_pred, class_names, cfg)
    plot_confusion_matrix(y_true, y_pred, class_names, cfg)
    save_error_analysis(y_true, y_pred, probs, cfg)

    run_noise_robustness(model, dataloader, cfg)
    run_ablation_study(cfg)

    print("\nAnalysis completed successfully.")

if __name__ == "__main__":
    main()
