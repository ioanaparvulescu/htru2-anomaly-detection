"""Select configurations on validation F1, then evaluate held-out test splits."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "HTRU_2.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
SEEDS = [42, 43, 44, 45, 46]
FEATURES = ["profile_mean", "profile_std", "profile_excess_kurtosis", "profile_skewness", "dm_snr_mean", "dm_snr_std", "dm_snr_excess_kurtosis", "dm_snr_skewness"]


def make_model(method, hp, seed):
    if method == "PCA":
        return PCA(n_components=int(hp), svd_solver="full", random_state=seed)
    return IsolationForest(n_estimators=100, max_samples=int(hp), contamination="auto", random_state=seed, n_jobs=-1)


def score(model, method, X):
    if method == "PCA":
        reconstruction = model.inverse_transform(model.transform(X))
        return np.sum((X - reconstruction) ** 2, axis=1)
    return -model.score_samples(X)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    validation = pd.read_csv(RESULTS / "model_sensitivity.csv")
    # Average validation F1 by full configuration. No test information enters selection.
    configs = []
    for method, group in validation.groupby("method"):
        hp_name = "n_components" if method == "PCA" else "max_samples"
        grouped = group.groupby(["representation", hp_name, "quantile"], as_index=False).agg(
            mean_validation_f1=("f1", "mean"), validation_f1_std=("f1", "std"))
        best = grouped.sort_values(["mean_validation_f1", "representation", hp_name, "quantile"], ascending=[False, True, True, True]).iloc[0]
        configs.append({"method": method, "representation": best.representation, "hp_name": hp_name,
                        "hp": int(best[hp_name]), "quantile": int(best["quantile"]),
                        "validation_f1": float(best.mean_validation_f1)})
    config_by_method = {item["method"]: item for item in configs}

    data = pd.read_csv(DATA, header=None, names=FEATURES + ["target"])
    run_rows, runs = [], {}
    prevalence = float(data.target.mean())
    for seed in SEEDS:
        train, rem = train_test_split(data, test_size=.4, random_state=seed, stratify=data.target)
        val, test = train_test_split(rem, test_size=.5, random_state=seed, stratify=rem.target)
        yval, ytest = val.target.to_numpy(), test.target.to_numpy()
        for method, cfg in config_by_method.items():
            transform = StandardScaler() if cfg["representation"] == "standard" else PowerTransformer(method="yeo-johnson", standardize=True)
            Xtr = transform.fit_transform(train[FEATURES])
            Xv = transform.transform(val[FEATURES])
            Xt = transform.transform(test[FEATURES])
            model = make_model(method, cfg["hp"], seed)
            start = perf_counter(); model.fit(Xtr); train_time = perf_counter() - start
            start = perf_counter(); val_scores = score(model, method, Xv); test_scores = score(model, method, Xt); infer_time = perf_counter() - start
            threshold = float(np.percentile(val_scores[yval == 0], cfg["quantile"]))
            pred = (test_scores > threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(ytest, pred, labels=[0, 1]).ravel()
            row = {"seed": seed, "method": method, "representation": cfg["representation"], "hyperparameter": cfg["hp"], "threshold_quantile": cfg["quantile"], "threshold": threshold,
                   "accuracy": accuracy_score(ytest, pred), "precision": precision_score(ytest, pred, zero_division=0),
                   "recall": recall_score(ytest, pred, zero_division=0), "f1": f1_score(ytest, pred, zero_division=0),
                   "fpr": fp / max(fp + tn, 1), "auroc": roc_auc_score(ytest, test_scores),
                   "average_precision": average_precision_score(ytest, test_scores), "positive_prevalence": prevalence,
                   "training_seconds": train_time, "inference_seconds": infer_time}
            run_rows.append(row)
            runs[(method, seed)] = {"test": test, "y": ytest, "scores": test_scores, "pred": pred, "threshold": threshold, "row": row}

    per_run = pd.DataFrame(run_rows)
    per_run.to_csv(RESULTS / "test_per_run.csv", index=False)
    metrics = ["accuracy", "precision", "recall", "f1", "fpr", "auroc", "average_precision", "positive_prevalence", "training_seconds", "inference_seconds"]
    summary_rows = []
    for method, group in per_run.groupby("method"):
        row = {"method": method}
        for metric in metrics:
            row[metric + "_mean"] = group[metric].mean()
            row[metric + "_std"] = group[metric].std(ddof=1)
        row.update({"representation": config_by_method[method]["representation"], "hyperparameter": config_by_method[method]["hp"], "threshold_quantile": config_by_method[method]["quantile"]})
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "test_comparison.csv", index=False)
    summary.to_markdown(RESULTS / "test_comparison.md", index=False, floatfmt=".4f")

    # Seed 42 figures
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, method in zip(axes, ["PCA", "IsolationForest"]):
        r = runs[(method, 42)]
        sns.heatmap(confusion_matrix(r["y"], r["pred"], labels=[0, 1]), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set(title=f"{method} (seed 42)", xlabel="Predicted", ylabel="Actual", xticklabels=["Normal", "Anomaly"], yticklabels=["Normal", "Anomaly"])
    fig.tight_layout(); fig.savefig(FIGURES / "confusion_matrices.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for method in config_by_method:
        r = runs[(method, 42)]; fpr, tpr, _ = roc_curve(r["y"], r["scores"])
        ax.plot(fpr, tpr, label=f"{method} (AUROC={roc_auc_score(r['y'], r['scores']):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=.5); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC curves (seed 42)"); ax.legend(); fig.tight_layout(); fig.savefig(FIGURES / "roc_curves.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for method in config_by_method:
        r = runs[(method, 42)]; precision, recall, _ = precision_recall_curve(r["y"], r["scores"])
        ax.plot(recall, precision, label=f"{method} (AP={average_precision_score(r['y'], r['scores']):.3f})")
    ax.axhline(prevalence, color="k", ls="--", label=f"Positive prevalence={prevalence:.3f}"); ax.set(xlabel="Recall", ylabel="Precision", title="Test precision-recall curves (seed 42)"); ax.legend(); fig.tight_layout(); fig.savefig(FIGURES / "pr_curves.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, method in zip(axes, ["PCA", "IsolationForest"]):
        r = runs[(method, 42)]
        ax.hist(r["scores"][r["y"] == 0], bins=45, alpha=.65, density=True, label="Normal")
        ax.hist(r["scores"][r["y"] == 1], bins=45, alpha=.65, density=True, label="Anomaly")
        ax.axvline(r["threshold"], color="black", ls="--", label=f"Validation threshold={r['threshold']:.3g}")
        ax.set(title=method, xlabel="Anomaly score", ylabel="Density"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "score_distributions.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, method in zip(axes, ["PCA", "IsolationForest"]):
        g = validation[validation.method == method]
        hp_name = "n_components" if method == "PCA" else "max_samples"
        for rep, rg in g.groupby("representation"):
            by_hp = rg.groupby(hp_name).agg(f1=("f1", "mean"), auroc=("validation_auroc", "mean"))
            ax.plot(by_hp.index, by_hp.f1, marker="o", label=f"{rep} F1")
            ax.plot(by_hp.index, by_hp.auroc, marker="x", ls="--", label=f"{rep} AUROC")
        ax.set(title=f"{method}: validation sensitivity", xlabel=hp_name, ylabel="Metric"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "sensitivity_analysis.png", dpi=300); plt.close(fig)

    errors = []
    for method in config_by_method:
        r = runs[(method, 42)]
        frame = r["test"].copy(); frame["anomaly_score"] = r["scores"]; frame["predicted"] = r["pred"]
        fp = frame[(frame.target == 0) & (frame.predicted == 1)].nlargest(5, "anomaly_score").assign(method=method, error_type="FP")
        fn = frame[(frame.target == 1) & (frame.predicted == 0)].nsmallest(5, "anomaly_score").assign(method=method, error_type="FN")
        errors.extend([fp, fn])
    pd.concat(errors).loc[:, ["method", "error_type", "anomaly_score", "predicted", "target"] + FEATURES].to_csv(RESULTS / "error_analysis_fp_fn.csv", index=False)

    print("Selected on mean validation F1 only:")
    print(pd.DataFrame(configs).to_string(index=False))
    print("\nHeld-out test results (mean ± std over 5 seeds):")
    print(summary[["method", "accuracy_mean", "accuracy_std", "precision_mean", "precision_std", "recall_mean", "recall_std", "f1_mean", "f1_std", "fpr_mean", "fpr_std", "auroc_mean", "auroc_std", "average_precision_mean", "average_precision_std", "training_seconds_mean", "inference_seconds_mean"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved comparison, per-run metrics, error analysis, and 5 figures in results/.")

if __name__ == "__main__":
    main()
