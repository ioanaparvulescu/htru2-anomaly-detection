"""EDA, stratified splitting, and train-only feature transformations for HTRU2."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "HTRU_2.csv"
RESULTS_DIR = ROOT / "results"
SEED = 42
FEATURES = [
    "profile_mean", "profile_std", "profile_excess_kurtosis", "profile_skewness",
    "dm_snr_mean", "dm_snr_std", "dm_snr_excess_kurtosis", "dm_snr_skewness",
]
COLUMNS = FEATURES + ["target"]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH, header=None, names=COLUMNS)
    if data.shape[1] != 9 or not data["target"].isin([0, 1]).all():
        raise ValueError("Expected eight features and a binary target (0/1).")

    print("=== HTRU2 EDA ===")
    print(f"Rows: {len(data):,}")
    print(f"Missing values (all columns): {int(data.isna().sum().sum()):,}")
    counts = data["target"].value_counts().reindex([0, 1], fill_value=0)
    print("Class distribution:")
    for label, name in [(0, "normal/RFI"), (1, "anomaly/real pulsar")]:
        print(f"  {label} ({name}): {counts[label]:,} ({counts[label] / len(data) * 100:.3f}%)")
    stats = data[FEATURES].agg(["mean", "std", "min", "max"]).T
    stats["skewness"] = data[FEATURES].skew()
    stats = stats[["mean", "std", "skewness", "min", "max"]]
    print("\nFeature statistics (sample standard deviation):")
    print(stats.to_string(float_format=lambda value: f"{value:.6f}"))

    # Stratification is used only to preserve representative evaluation proportions.
    train, remainder = train_test_split(data, test_size=0.4, random_state=SEED, stratify=data.target)
    validation, test = train_test_split(remainder, test_size=0.5, random_state=SEED, stratify=remainder.target)
    splits = {"train": train, "validation": validation, "test": test}
    split_rows = []
    for name, frame in splits.items():
        row = {"split": name, "rows": len(frame)}
        row.update({f"class_{label}_count": int((frame.target == label).sum()) for label in (0, 1)})
        row.update({f"class_{label}_percent": float((frame.target == label).mean() * 100) for label in (0, 1)})
        split_rows.append(row)
    pd.DataFrame(split_rows).to_csv(RESULTS_DIR / "dataset_splits.csv", index=False)
    stats.to_csv(RESULTS_DIR / "feature_statistics.csv", index_label="feature")

    X_train = train[FEATURES]
    representations = {
        "standard": StandardScaler(),
        "yeo_johnson": PowerTransformer(method="yeo-johnson", standardize=True),
    }
    for name, transformer in representations.items():
        transformer.fit(X_train)
        for split_name, frame in splits.items():
            transformed = transformer.transform(frame[FEATURES])
            pd.DataFrame(transformed, columns=FEATURES, index=frame.index).sort_index().to_csv(
                RESULTS_DIR / f"X_{split_name}_{name}.csv", index=False
            )

    print("\nSplit summary (stratified, seed=42):")
    print(pd.DataFrame(split_rows).to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nTrain-only fitted representations saved: StandardScaler and Yeo-Johnson PowerTransformer.")
    print("Tables and transformed feature matrices saved under results/.")


if __name__ == "__main__":
    main()
