
"""
SE 512: Data Mining for Software Engineering

Research Project:
Unsupervised Anomaly Detection in Software System Logs

Purpose:
Explore the HDFS_v1 dataset, validate its structure,
calculate descriptive statistics, and generate visualizations.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Define project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "preprocessed"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 65)
    print("HDFS DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    # 1. Load the dataset
    print("\n[1] Loading dataset...")

    events = pd.read_csv(
        DATA_DIR / "Event_occurrence_matrix.csv"
    )

    labels = pd.read_csv(
        DATA_DIR / "anomaly_label.csv"
    )

    templates = pd.read_csv(
        DATA_DIR / "HDFS.log_templates.csv"
    )

    print("Event matrix shape:", events.shape)
    print("Label dataset shape:", labels.shape)
    print("Event templates shape:", templates.shape)

    # 2. Identify event feature columns
    feature_columns = [f"E{i}" for i in range(1, 30)]

    print("\n[2] Dataset structure")

    print("Total sessions:", len(events))
    print("Total columns:", len(events.columns))
    print("Total event features:", len(feature_columns))

    print("\nFeature columns:")
    print(feature_columns)

    # 3. Check data quality
    print("\n[3] Data quality checks")

    missing_features = int(
        events[feature_columns].isna().sum().sum()
    )

    duplicate_rows = int(events.duplicated().sum())

    duplicate_event_ids = int(
        events["BlockId"].duplicated().sum()
    )

    duplicate_label_ids = int(
        labels["BlockId"].duplicated().sum()
    )

    print("Missing values by column:")
    print(events.isna().sum())

    print("\nMissing event values:", missing_features)
    print("Duplicate complete rows:", duplicate_rows)
    print("Duplicate event block IDs:", duplicate_event_ids)
    print("Duplicate label block IDs:", duplicate_label_ids)

    if missing_features > 0:
        raise ValueError("Missing event values detected.")

    if duplicate_event_ids or duplicate_label_ids:
        raise ValueError("Duplicate block IDs detected.")

    if (
        events["BlockId"].isna().any()
        or labels["BlockId"].isna().any()
    ):
        raise ValueError("Missing block IDs detected.")

    # 4. Validate and merge ground-truth labels
    print("\n[4] Ground-truth label validation")

    labels = labels.rename(
        columns={"Label": "GroundTruth"}
    )

    data = events.merge(
        labels,
        on="BlockId",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    unmatched = int(
        (data["_merge"] != "both").sum()
    )

    print("Unmatched block IDs:", unmatched)

    if unmatched > 0:
        raise ValueError("Dataset and labels do not match.")

    data = data.drop(columns="_merge")

    print("\nLabel consistency:")
    print(pd.crosstab(data["Label"], data["GroundTruth"]))

    if not data["GroundTruth"].isin(
        ["Normal", "Anomaly"]
    ).all():
        raise ValueError("Unexpected ground-truth labels.")

    label_mismatch = int(
        (
            data["Label"].map(
                {"Success": "Normal", "Fail": "Anomaly"}
            ) != data["GroundTruth"]
        ).sum()
    )

    print("Label mismatches:", label_mismatch)

    if label_mismatch > 0:
        raise ValueError("Inconsistent dataset labels.")

    # 5. Validate numerical event features
    print("\n[5] Numerical feature validation")

    X = data[feature_columns]

    values = X.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite event values detected.")

    negative_values = int((values < 0).sum())

    non_integer_values = int(
        (values != np.floor(values)).sum()
    )

    print("Negative event values:", negative_values)
    print("Non-integer event counts:", non_integer_values)

    if negative_values or non_integer_values:
        raise ValueError("Invalid event counts detected.")

    repeated_patterns = int(X.duplicated().sum())

    zero_event_sessions = int(
        (X.sum(axis=1) == 0).sum()
    )

    print("Repeated feature patterns:", repeated_patterns)
    print("Zero-event sessions:", zero_event_sessions)

    # 6. Analyze class distribution
    print("\n[6] Class distribution")

    distribution = (
        data["GroundTruth"]
        .value_counts()
        .reindex(["Normal", "Anomaly"], fill_value=0)
    )

    percentages = distribution / len(data) * 100

    class_summary = pd.DataFrame({
        "Count": distribution,
        "Percentage": percentages
    })

    print(class_summary.round(4))

    class_summary.to_csv(
        METRICS_DIR / "class_distribution.csv"
    )

    # 7. Calculate event feature statistics
    print("\n[7] Event feature statistics")

    feature_statistics = X.describe().T

    feature_statistics["TotalCount"] = X.sum()

    feature_statistics["NonZeroSessions"] = (
        X > 0
    ).sum()

    feature_statistics["ZeroPercentage"] = (
        (X == 0).mean() * 100
    )

    feature_statistics.to_csv(
        METRICS_DIR / "feature_statistics.csv"
    )

    print(
        feature_statistics[
            ["mean", "std", "min", "max", "TotalCount"]
        ].round(2)
    )

    # 8. Analyze session lengths
    print("\n[8] Session length analysis")

    data["SessionLength"] = X.sum(axis=1)

    session_statistics = data.groupby(
        "GroundTruth"
    )["SessionLength"].describe()

    print(session_statistics.round(2))

    session_statistics.to_csv(
        METRICS_DIR / "session_statistics.csv"
    )

    # 9. Compare event frequencies by class
    print("\n[9] Normal versus anomalous event frequencies")

    event_comparison = data.groupby(
        "GroundTruth"
    )[feature_columns].mean().T

    event_comparison = event_comparison.reindex(
        columns=["Normal", "Anomaly"]
    )

    event_comparison = (
        event_comparison
        .rename_axis("EventId")
        .reset_index()
        .merge(templates, on="EventId", how="left")
    )

    event_comparison.to_csv(
        METRICS_DIR / "event_comparison.csv",
        index=False
    )

    print(event_comparison.round(3).to_string(index=False))

    # 10. Generate class distribution chart
    print("\n[10] Generating research visualizations...")

    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        distribution.index,
        distribution.values,
        color=["steelblue", "indianred"]
    )

    for bar, count, percentage in zip(
        bars, distribution.values, percentages.values
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n({percentage:.2f}%)",
            ha="center",
            va="bottom"
        )

    plt.ylim(0, distribution.max() * 1.15)
    plt.title("HDFS Session Class Distribution")
    plt.xlabel("Session Class")
    plt.ylabel("Number of Sessions")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # 11. Generate event occurrence chart
    total_events = X.sum().sort_values(ascending=False)

    plt.figure(figsize=(11, 5))

    plt.bar(
        total_events.index,
        total_events.values,
        color="steelblue"
    )

    plt.yscale("symlog", linthresh=1)
    plt.title("Total Occurrence of HDFS Log Events")
    plt.xlabel("Event ID")
    plt.ylabel("Event Count (Symmetric Log Scale)")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "event_occurrences.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # 12. Compare average event counts
    event_comparison.set_index("EventId")[
        ["Normal", "Anomaly"]
    ].plot(
        kind="bar",
        figsize=(12, 5),
        color=["steelblue", "indianred"]
    )

    plt.title("Average Event Counts by Session Class")
    plt.xlabel("Event ID")
    plt.ylabel("Mean Event Count")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "normal_vs_anomaly_events.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # 13. Compare session length distributions
    normal_lengths = data.loc[
        data["GroundTruth"] == "Normal",
        "SessionLength"
    ]

    anomaly_lengths = data.loc[
        data["GroundTruth"] == "Anomaly",
        "SessionLength"
    ]

    plt.figure(figsize=(8, 5))

    plt.hist(
        np.log1p(normal_lengths),
        bins=60,
        density=True,
        alpha=0.6,
        label="Normal",
        color="steelblue"
    )

    plt.hist(
        np.log1p(anomaly_lengths),
        bins=60,
        density=True,
        alpha=0.6,
        label="Anomaly",
        color="indianred"
    )

    plt.title("Session Length Distribution")
    plt.xlabel("Log(1 + Events per Session)")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "session_length_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # 14. Save the dataset summary
    summary = {
        "TotalSessions": len(data),
        "EventFeatures": len(feature_columns),
        "EventTemplates": len(templates),
        "NormalSessions": int(distribution["Normal"]),
        "AnomalySessions": int(distribution["Anomaly"]),
        "AnomalyPercentage": float(percentages["Anomaly"]),
        "MissingEventValues": missing_features,
        "DuplicateRows": duplicate_rows,
        "DuplicateBlockIds": duplicate_event_ids,
        "DuplicateLabelBlockIds": duplicate_label_ids,
        "UnmatchedBlockIds": unmatched,
        "LabelMismatches": label_mismatch,
        "NegativeEventValues": negative_values,
        "NonIntegerEventCounts": non_integer_values,
        "RepeatedFeaturePatterns": repeated_patterns,
        "ZeroEventSessions": zero_event_sessions,
        "TotalEventOccurrences": int(X.sum().sum()),
        "AverageSessionLength": float(
            data["SessionLength"].mean()
        )
    }

    pd.DataFrame([summary]).to_csv(
        METRICS_DIR / "dataset_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nDataset summary:")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nStatistics saved in:")
    print(METRICS_DIR)

    print("\nFigures saved in:")
    print(FIGURES_DIR)


if __name__ == "__main__":
    main()
