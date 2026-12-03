
"""
SE 512: Data Mining for Software Engineering

Research Project:
Unsupervised Anomaly Detection in Software System Logs

Purpose:
Analyze the completed experiments, calculate statistical
summaries, and generate research figures.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHMS = [
    "Isolation Forest",
    "Local Outlier Factor",
    "One-Class SVM"
]

REPRESENTATIONS = ["Raw", "Normalized"]

CONTAMINATIONS = [0, 3, 5]

COLORS = {
    "Isolation Forest": "#4477AA",
    "Local Outlier Factor": "#228833",
    "One-Class SVM": "#AA3377"
}

MARKERS = {
    "Isolation Forest": "o",
    "Local Outlier Factor": "s",
    "One-Class SVM": "^"
}


def save_figure(name):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        FIGURES_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close()


def main():

    print("=" * 65)
    print("HDFS FINAL EXPERIMENTAL RESULTS ANALYSIS")
    print("=" * 65)

    # 1. Load completed experiment results

    results = pd.read_csv(
        METRICS_DIR / "experiment_results.csv"
    )

    patterns = pd.read_csv(
        METRICS_DIR / "pattern_results.csv"
    )

    print("\n[1] Loaded experiment results")
    print("Experimental records:", len(results))
    print("Pattern records:", len(patterns))

    keys = [
        "Algorithm",
        "Seed",
        "Representation",
        "ContaminationPercentage"
    ]

    if len(results) != 54:
        raise ValueError(
            "Expected exactly 54 experimental records."
        )

    if results.duplicated(keys).any():
        raise ValueError(
            "Duplicate experimental configurations."
        )

    expected = {
        (a, s, r, c)
        for a in ALGORITHMS
        for s in [42, 123, 2026]
        for r in REPRESENTATIONS
        for c in CONTAMINATIONS
    }

    observed = set(
        results[keys].itertuples(
            index=False, name=None
        )
    )

    if observed != expected:
        raise ValueError(
            "Incomplete experimental configurations."
        )

    # Verify confusion matrix counts

    cm_total = results[
        [
            "TrueNegatives",
            "FalsePositives",
            "FalseNegatives",
            "TruePositives"
        ]
    ].sum(axis=1)

    if not cm_total.eq(
        results["TestingSize"]
    ).all():
        raise ValueError(
            "Invalid confusion matrix totals."
        )

    # Verify F1-scores against confusion matrix

    tp = results["TruePositives"]
    fp = results["FalsePositives"]
    fn = results["FalseNegatives"]

    calculated_f1 = (
        2 * tp / (2 * tp + fp + fn)
    ).fillna(0)

    if not np.allclose(
        calculated_f1,
        results["F1Score"]
    ):
        raise ValueError(
            "F1-score consistency check failed."
        )

    print("Experimental validation: Passed")

    # 2. Calculate mean and standard deviation

    print("\n[2] Calculating statistical summaries")

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1Score",
        "ROCAUC",
        "AveragePrecision",
        "FalsePositiveRate",
        "FalseNegativeRate",
        "TrainingTimeSeconds",
        "DetectionTimeSeconds",
        "ValidationAlertPercentage",
        "PredictedAnomalyPercentage"
    ]

    group_columns = [
        "Algorithm",
        "Representation",
        "ContaminationPercentage"
    ]

    summary = results.groupby(
        group_columns
    )[metric_columns].agg(
        ["mean", "std"]
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        METRICS_DIR / "statistical_summary.csv",
        index=False
    )

    print(
        summary[
            group_columns + [
                "F1Score_mean",
                "F1Score_std",
                "ROCAUC_mean",
                "AveragePrecision_mean",
                "FalsePositiveRate_mean"
            ]
        ].round(4).to_string(index=False)
    )

    # 3. Generate F1-score comparison table

    f1_table = summary.pivot(
        index=["Algorithm", "Representation"],
        columns="ContaminationPercentage",
        values="F1Score_mean"
    )

    f1_table.to_csv(
        METRICS_DIR / "f1_comparison_table.csv"
    )

    print("\n[3] F1-score comparison")
    print(f1_table.round(4))

    # 4. Calculate normalization impact

    raw = results[
        results["Representation"] == "Raw"
    ]

    normalized = results[
        results["Representation"] == "Normalized"
    ]

    paired = raw.merge(
        normalized,
        on=[
            "Algorithm",
            "Seed",
            "ContaminationPercentage"
        ],
        suffixes=("_Raw", "_Normalized"),
        validate="one_to_one"
    )

    for metric in [
        "F1Score",
        "ROCAUC",
        "AveragePrecision",
        "Recall"
    ]:

        paired[f"{metric}_Difference"] = (
            paired[f"{metric}_Normalized"]
            - paired[f"{metric}_Raw"]
        )

    normalization_summary = paired.groupby(
        ["Algorithm", "ContaminationPercentage"]
    )[
        [
            "F1Score_Difference",
            "ROCAUC_Difference",
            "AveragePrecision_Difference",
            "Recall_Difference"
        ]
    ].agg(["mean", "std"])

    normalization_summary.columns = [
        f"{metric}_{stat}"
        for metric, stat
        in normalization_summary.columns
    ]

    normalization_summary.reset_index().to_csv(
        METRICS_DIR / "normalization_impact.csv",
        index=False
    )

    # 5. Calculate contamination impact

    impact_records = []

    for algorithm in ALGORITHMS:

        for representation in REPRESENTATIONS:

            subset = summary[
                (summary["Algorithm"] == algorithm)
                & (
                    summary["Representation"]
                    == representation
                )
            ].set_index(
                "ContaminationPercentage"
            )

            baseline = subset.loc[
                0, "F1Score_mean"
            ]

            for level in [3, 5]:

                current = subset.loc[
                    level, "F1Score_mean"
                ]

                impact_records.append({
                    "Algorithm": algorithm,
                    "Representation": representation,
                    "ContaminationPercentage": level,
                    "BaselineF1": baseline,
                    "CurrentF1": current,
                    "AbsoluteChange": (
                        current - baseline
                    ),
                    "RelativeChangePercentage": (
                        (current - baseline)
                        / baseline * 100
                        if baseline != 0
                        else np.nan
                    )
                })

    impact = pd.DataFrame(impact_records)

    impact.to_csv(
        METRICS_DIR / "contamination_impact.csv",
        index=False
    )

    print("\n[4] Contamination impact")
    print(
        impact.round(4).to_string(index=False)
    )

    # 6. Computational efficiency

    efficiency = results.groupby(
        "Algorithm"
    )[
        [
            "TrainingTimeSeconds",
            "DetectionTimeSeconds"
        ]
    ].agg(["mean", "std"])

    efficiency.columns = [
        f"{metric}_{stat}"
        for metric, stat in efficiency.columns
    ]

    efficiency.to_csv(
        METRICS_DIR / "computational_efficiency.csv"
    )

    print("\n[5] Computational efficiency")
    print(efficiency.round(4))

    # 7. Seen versus unseen pattern analysis

    print("\n[6] Analyzing feature-pattern groups")

    # Recall and F1 are not meaningful for
    # groups containing no actual anomalies.

    patterns.loc[
        patterns["AnomalySessions"] == 0,
        ["Recall", "F1Score"]
    ] = np.nan

    patterns.loc[
        patterns["NormalSessions"] == 0,
        "FalsePositiveRate"
    ] = np.nan

    pattern_summary = patterns.groupby(
        [
            "Algorithm",
            "Representation",
            "ContaminationPercentage",
            "PatternGroup"
        ]
    ).agg(
        MeanSessions=("Sessions", "mean"),
        MeanAnomalies=("AnomalySessions", "mean"),
        MeanRecall=("Recall", "mean"),
        MeanF1=("F1Score", "mean"),
        MeanFPR=("FalsePositiveRate", "mean"),
        ValidRecallRuns=("Recall", "count")
    ).reset_index()

    pattern_summary.to_csv(
        METRICS_DIR / "pattern_statistical_summary.csv",
        index=False
    )

    print(
        pattern_summary.round(4)
        .to_string(index=False)
    )

    # 8. Overall descriptive algorithm summary

    overall = results.groupby(
        "Algorithm"
    )[metric_columns].mean()

    overall.to_csv(
        METRICS_DIR / "overall_algorithm_summary.csv"
    )

    # 9. Plot contamination impact
    # Error bars show standard deviation
    # across the three random seeds.

    print("\n[7] Generating research figures")

    for representation in REPRESENTATIONS:

        plt.figure(figsize=(7, 4.5))

        for algorithm in ALGORITHMS:

            subset = summary[
                (summary["Algorithm"] == algorithm)
                & (
                    summary["Representation"]
                    == representation
                )
            ].sort_values(
                "ContaminationPercentage"
            )

            plt.errorbar(
                subset["ContaminationPercentage"],
                subset["F1Score_mean"],
                yerr=subset["F1Score_std"],
                marker=MARKERS[algorithm],
                color=COLORS[algorithm],
                linewidth=1.8,
                capsize=4,
                label=algorithm
            )

        plt.xlabel("Training contamination (%)")
        plt.ylabel("Mean F1-score")
        plt.xticks(CONTAMINATIONS)
        plt.ylim(0, 1.05)
        plt.grid(axis="y", alpha=0.25)
        plt.legend(fontsize=8)

        save_figure(
            f"f1_contamination_{representation.lower()}"
        )

    # 10. Generate F1-score heatmap

    heatmap = f1_table.reindex(
        pd.MultiIndex.from_product(
            [ALGORITHMS, REPRESENTATIONS],
            names=["Algorithm", "Representation"]
        )
    )

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    values = heatmap.to_numpy()

    im = ax.imshow(
        values,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(heatmap.columns)),
        [
            f"{level}%"
            for level in heatmap.columns
        ]
    )

    ax.set_yticks(
        range(len(heatmap)),
        [
            f"{algorithm} - {representation}"
            for algorithm, representation
            in heatmap.index
        ],
        fontsize=8
    )

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            ax.text(
                j,
                i,
                f"{values[i, j]:.3f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if values[i, j] > 0.65
                    else "black"
                )
            )

    ax.set_xlabel("Training contamination")
    fig.colorbar(im, ax=ax, label="Mean F1-score")

    save_figure("f1_performance_heatmap")

    # 11. Plot normalization impact

    norm_plot = paired.groupby(
        ["Algorithm", "ContaminationPercentage"]
    )["F1Score_Difference"].mean().unstack()

    norm_plot = norm_plot.reindex(ALGORITHMS)

    norm_plot.plot(
        kind="bar",
        figsize=(7, 4.5),
        color=["#4477AA", "#EEAA33", "#228833"]
    )

    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("F1 change (normalized minus raw)")
    plt.xlabel("")
    plt.xticks(rotation=15)
    plt.legend(
        title="Contamination (%)",
        fontsize=8
    )

    save_figure("normalization_impact")

    # 12. Plot computational efficiency

    efficiency_plot = results.groupby(
        "Algorithm"
    )[
        [
            "TrainingTimeSeconds",
            "DetectionTimeSeconds"
        ]
    ].mean().reindex(ALGORITHMS)

    efficiency_plot.columns = [
        "Training",
        "Detection"
    ]

    efficiency_plot.plot(
        kind="bar",
        figsize=(7, 4),
        color=["#4477AA", "#EEAA33"]
    )

    plt.ylabel("Mean execution time (seconds)")
    plt.xlabel("")
    plt.xticks(rotation=15)
    plt.legend()

    save_figure("computational_efficiency")

    # 13. Plot ROC-AUC under contamination

    for representation in REPRESENTATIONS:

        plt.figure(figsize=(7, 4.5))

        for algorithm in ALGORITHMS:

            subset = summary[
                (summary["Algorithm"] == algorithm)
                & (
                    summary["Representation"]
                    == representation
                )
            ].sort_values(
                "ContaminationPercentage"
            )

            plt.errorbar(
                subset["ContaminationPercentage"],
                subset["ROCAUC_mean"],
                yerr=subset["ROCAUC_std"],
                marker=MARKERS[algorithm],
                color=COLORS[algorithm],
                capsize=4,
                label=algorithm
            )

        plt.axhline(
            0.5,
            linestyle="--",
            color="gray",
            linewidth=1,
            label="Random ranking"
        )

        plt.xlabel("Training contamination (%)")
        plt.ylabel("Mean ROC-AUC")
        plt.xticks(CONTAMINATIONS)
        plt.ylim(0, 1.05)
        plt.legend(fontsize=8)
        plt.grid(axis="y", alpha=0.25)

        save_figure(
            f"roc_auc_{representation.lower()}"
        )

    # 14. Generate average precision graph

    for representation in REPRESENTATIONS:

        plt.figure(figsize=(7, 4.5))

        for algorithm in ALGORITHMS:

            subset = summary[
                (summary["Algorithm"] == algorithm)
                & (
                    summary["Representation"]
                    == representation
                )
            ].sort_values(
                "ContaminationPercentage"
            )

            plt.errorbar(
                subset["ContaminationPercentage"],
                subset["AveragePrecision_mean"],
                yerr=subset["AveragePrecision_std"],
                marker=MARKERS[algorithm],
                color=COLORS[algorithm],
                capsize=4,
                label=algorithm
            )

        plt.axhline(
            586 / 20000,
            color="gray",
            linestyle="--",
            label="Anomaly prevalence"
        )

        plt.xlabel("Training contamination (%)")
        plt.ylabel("Mean average precision")
        plt.xticks(CONTAMINATIONS)
        plt.ylim(0, 1.05)
        plt.legend(fontsize=8)
        plt.grid(axis="y", alpha=0.25)

        save_figure(
            f"average_precision_{representation.lower()}"
        )

    # 15. Generate confusion matrices
    # Representative seed: 42

    for algorithm in ALGORITHMS:

        for contamination in [0, 5]:

            record = results[
                (results["Algorithm"] == algorithm)
                & (results["Seed"] == 42)
                & (results["Representation"] == "Raw")
                & (
                    results["ContaminationPercentage"]
                    == contamination
                )
            ].iloc[0]

            matrix = np.array([
                [
                    record["TrueNegatives"],
                    record["FalsePositives"]
                ],
                [
                    record["FalseNegatives"],
                    record["TruePositives"]
                ]
            ], dtype=int)

            # Use row-normalized colors while
            # displaying actual session counts.

            percentages = (
                matrix
                / matrix.sum(axis=1, keepdims=True)
            )

            fig, ax = plt.subplots(
                figsize=(4.5, 4)
            )

            ax.imshow(
                percentages,
                cmap="Blues",
                vmin=0,
                vmax=1
            )

            for i in range(2):

                for j in range(2):

                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]:,}\n"
                        f"{percentages[i, j]:.1%}",
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if percentages[i, j] > 0.6
                            else "black"
                        )
                    )

            ax.set_xticks(
                [0, 1], ["Normal", "Anomaly"]
            )

            ax.set_yticks(
                [0, 1], ["Normal", "Anomaly"]
            )

            ax.set_xlabel("Predicted class")
            ax.set_ylabel("Actual class")

            ax.set_title(
                f"{algorithm}\n"
                f"{contamination}% contamination"
            )

            filename = algorithm.lower().replace(
                " ", "_"
            )

            save_figure(
                f"confusion_{filename}_{contamination}"
            )

    # 16. Final summary

    print("\n" + "=" * 65)
    print("FINAL RESULTS ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nOverall descriptive averages:")

    print(
        overall[
            [
                "F1Score",
                "ROCAUC",
                "AveragePrecision",
                "TrainingTimeSeconds",
                "DetectionTimeSeconds"
            ]
        ].round(4)
    )

    print("\nStatistical summaries saved in:")
    print(METRICS_DIR)

    print("\nResearch figures saved in:")
    print(FIGURES_DIR)


if __name__ == "__main__":
    main()
