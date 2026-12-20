"""Train PCA and Isolation Forest across five stratified splits.

Scores are oriented so larger means more anomalous. For every model/run,
thresholds are the 90th, 95th, and 99th percentiles of scores among NORMAL
validation rows only. Validation labels are used only to identify this normal
calibration subset and to report validation metrics; test rows/labels are never
loaded or evaluated here. These quantiles target increasing false-alarm control.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "HTRU_2.csv"
OUT = ROOT / "results"
SEEDS = [42, 43, 44, 45, 46]
FEATURES = ["profile_mean", "profile_std", "profile_excess_kurtosis", "profile_skewness", "dm_snr_mean", "dm_snr_std", "dm_snr_excess_kurtosis", "dm_snr_skewness"]
REPRESENTATIONS = ("standard", "yeo_johnson")
QUANTILES = (90, 95, 99)


def evaluate(y, scores, threshold):
    pred = (scores > threshold).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0), "false_alarm_rate": float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1))}


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PATH, header=None, names=FEATURES + ["target"])
    rows = []
    for seed in SEEDS:
        train, rem = train_test_split(data, test_size=.4, random_state=seed, stratify=data.target)
        val, _test = train_test_split(rem, test_size=.5, random_state=seed, stratify=rem.target)
        yval = val.target.to_numpy()
        for representation in REPRESENTATIONS:
            transformer = StandardScaler() if representation == "standard" else PowerTransformer(method="yeo-johnson", standardize=True)
            Xtr = transformer.fit_transform(train[FEATURES])
            Xv = transformer.transform(val[FEATURES])
            configs = [("PCA", k) for k in (2, 3, 4, 5, 6)] + [("IsolationForest", n) for n in (128, 256, 512, 1024)]
            for method, hp in configs:
                if method == "PCA":
                    model = PCA(n_components=hp, svd_solver="full", random_state=seed)
                    start = perf_counter(); model.fit(Xtr); train_seconds = perf_counter() - start
                    start = perf_counter()
                    reconstructed = model.inverse_transform(model.transform(Xv))
                    scores = np.sum((Xv - reconstructed) ** 2, axis=1)
                    inference_seconds = perf_counter() - start
                    hp_name = "n_components"
                else:
                    model = IsolationForest(n_estimators=100, max_samples=hp, contamination="auto", random_state=seed, n_jobs=-1)
                    start = perf_counter(); model.fit(Xtr); train_seconds = perf_counter() - start
                    start = perf_counter(); scores = -model.score_samples(Xv); inference_seconds = perf_counter() - start
                    hp_name = "max_samples"
                normal_scores = scores[yval == 0]
                for q in QUANTILES:
                    threshold = float(np.percentile(normal_scores, q))
                    metrics = evaluate(yval, scores, threshold)
                    rows.append({"seed": seed, "representation": representation, "method": method, hp_name: hp,
                                 "quantile": q, "threshold": threshold, "train_seconds": train_seconds,
                                 "inference_seconds": inference_seconds, "validation_auroc": roc_auc_score(yval, scores),
                                 "validation_ap": average_precision_score(yval, scores), **metrics})
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "model_runs.csv", index=False)
    summary = results.groupby(["method", "representation", "quantile"], as_index=False).agg(
        runs=("seed", "count"), f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        recall_mean=("recall", "mean"), false_alarm_mean=("false_alarm_rate", "mean"),
        auroc_mean=("validation_auroc", "mean"), ap_mean=("validation_ap", "mean"),
        train_seconds_mean=("train_seconds", "mean"), inference_seconds_mean=("inference_seconds", "mean"))
    # Hyperparameter sensitivity is retained separately at each quantile.
    results.to_csv(OUT / "model_sensitivity.csv", index=False)
    summary.to_csv(OUT / "model_summary.csv", index=False)
    print("=== Validation summary across 5 seeds ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved: results/model_runs.csv, results/model_sensitivity.csv, results/model_summary.csv")
    print("Test labels were not used. Scores: PCA squared reconstruction error; Isolation Forest -score_samples.")

if __name__ == "__main__":
    main()
