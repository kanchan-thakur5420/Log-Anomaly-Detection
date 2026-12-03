
"""
SE 512: Data Mining for Software Engineering

Research Project:
Unsupervised Anomaly Detection in Software System Logs

Purpose:
Prepare raw and normalized event features for
the anomaly detection experiments.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Define project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "preprocessed"
OUTPUT_DIR = ROOT / "data" / "processed"
METRICS_DIR = ROOT / "results" / "metrics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("HDFS DATA PREPROCESSING AND FEATURE PREPARATION")
    print("=" * 65)

    # 1. Load event counts and ground-truth labels
    print("\n[1] Loading dataset...")

    events = pd.read_csv(
        DATA_DIR / "Event_occurrence_matrix.csv"
    )

    labels = pd.read_csv(
        DATA_DIR / "anomaly_label.csv"
    )

    feature_columns = [
        f"E{i}" for i in range(1, 30)
    ]

    print("Total sessions:", len(events))
    print("Original event features:", len(feature_columns))

    # 2. Align features with ground-truth labels
    print("\n[2] Aligning ground-truth labels...")

    data = events[["BlockId"] + feature_columns].merge(
        labels.rename(columns={"Label": "GroundTruth"}),
        on="BlockId",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not data["_merge"].eq("both").all():
        raise ValueError("Unmatched block IDs detected.")

    data = data.drop(columns="_merge")

    if data["BlockId"].isna().any():
        raise ValueError("Missing block IDs.")

    if not data["GroundTruth"].isin(
        ["Normal", "Anomaly"]
    ).all():
        raise ValueError("Invalid ground-truth labels.")

    # Encode labels: Normal = 0, Anomaly = 1
    y = data["GroundTruth"].map({
        "Normal": 0,
        "Anomaly": 1
    }).astype(np.int8)

    print("Normal sessions:", int((y == 0).sum()))
    print("Anomalous sessions:", int((y == 1).sum()))

    # 3. Validate numerical event features
    print("\n[3] Validating event features...")

    X = data[feature_columns].copy()

    values = X.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError("Missing or non-finite values.")

    if (values < 0).any():
        raise ValueError("Negative event counts.")

    if (values != np.floor(values)).any():
        raise ValueError("Non-integer event counts.")

    # 4. Calculate original session lengths
    print("\n[4] Calculating session lengths...")

    session_lengths = X.sum(axis=1)

    if (session_lengths == 0).any():
        raise ValueError("Empty sessions detected.")

    print("Minimum length:", session_lengths.min())
    print("Maximum length:", session_lengths.max())
    print("Average length:", session_lengths.mean())

    # 5. Create normalized event frequencies
    print("\n[5] Normalizing event frequencies...")

    X_normalized = X.div(
        session_lengths,
        axis=0
    )

    if not np.allclose(
        X_normalized.sum(axis=1),
        1.0
    ):
        raise ValueError("Normalization validation failed.")

    # 6. Remove the constant raw feature E22
    print("\n[6] Checking constant features...")

    constant_features = X.columns[
        X.nunique() == 1
    ].tolist()

    print("Constant raw features:", constant_features)

    if constant_features != ["E22"]:
        raise ValueError(
            "Unexpected constant feature structure."
        )

    X_raw = X.drop(columns=constant_features)

    X_normalized = X_normalized.drop(
        columns=constant_features
    )

    final_features = X_raw.columns.tolist()

    print("Final features:", len(final_features))

    # 7. Analyze repeated feature patterns
    print("\n[7] Analyzing feature patterns...")

    unique_raw = len(X_raw.drop_duplicates())

    unique_normalized = len(
        X_normalized.drop_duplicates()
    )

    print("Unique raw patterns:", unique_raw)

    print(
        "Unique normalized patterns:",
        unique_normalized
    )

    # Identify patterns associated with both labels
    pattern_data = X_raw.copy()
    pattern_data["Label"] = y.to_numpy()

    pattern_summary = pattern_data.groupby(
        final_features,
        sort=False
    )["Label"].agg(["size", "nunique", "sum"])

    conflicting_patterns = pattern_summary[
        pattern_summary["nunique"] > 1
    ]

    print(
        "Patterns containing both class labels:",
        len(conflicting_patterns)
    )

    print(
        "Sessions with conflicting patterns:",
        int(conflicting_patterns["size"].sum())
    )

    # 8. Save prepared datasets
    print("\n[8] Saving processed datasets...")

    np.savez_compressed(
        OUTPUT_DIR / "prepared_features.npz",

        X_raw=X_raw.to_numpy(dtype=np.float32),

        X_normalized=X_normalized.to_numpy(
            dtype=np.float32
        ),

        y=y.to_numpy(dtype=np.int8),

        block_ids=data["BlockId"].to_numpy(
            dtype=str
        ),

        feature_names=np.array(
            final_features,
            dtype=str
        ),

        session_lengths=session_lengths.to_numpy()
    )

    # Save feature names separately
    pd.DataFrame({
        "Feature": final_features
    }).to_csv(
        OUTPUT_DIR / "feature_names.csv",
        index=False
    )

    # 9. Save preprocessing summary
    summary = {
        "TotalSessions": len(data),
        "OriginalFeatures": len(feature_columns),
        "RemovedConstantFeatures": ", ".join(
            constant_features
        ),
        "FinalFeatures": len(final_features),
        "NormalSessions": int((y == 0).sum()),
        "AnomalySessions": int((y == 1).sum()),
        "UniqueRawPatterns": unique_raw,
        "UniqueNormalizedPatterns": unique_normalized,
        "ConflictingRawPatterns": len(
            conflicting_patterns
        ),
        "SessionsWithConflictingPatterns": int(
            conflicting_patterns["size"].sum()
        ),
        "MinimumSessionLength": int(
            session_lengths.min()
        ),
        "MaximumSessionLength": int(
            session_lengths.max()
        ),
        "AverageSessionLength": float(
            session_lengths.mean()
        )
    }

    pd.DataFrame([summary]).to_csv(
        METRICS_DIR / "preprocessing_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nRaw feature matrix:", X_raw.shape)

    print(
        "Normalized feature matrix:",
        X_normalized.shape
    )

    print("Label array:", y.shape)

    print("\nPreprocessing summary:")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nProcessed dataset saved to:")
    print(OUTPUT_DIR / "prepared_features.npz")


if __name__ == "__main__":
    main()
