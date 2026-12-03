
"""
SE 512: Data Mining for Software Engineering

Research Project:
Unsupervised Anomaly Detection in Software System Logs

Purpose:
Train, evaluate, and compare anomaly detection
algorithms under controlled experimental conditions.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

from models import get_models
from evaluation import evaluate_model


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
SPLIT_DIR = DATA_DIR / "splits"
METRICS_DIR = ROOT / "results" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)


# Experimental configuration
RANDOM_SEEDS = [42, 123, 2026]

CONTAMINATION_LEVELS = [0, 3, 5]

REPRESENTATIONS = ["Raw", "Normalized"]

ALERT_RATE = 0.03


def get_anomaly_scores(model, X):

    # All selected sklearn models assign lower
    # score_samples values to more unusual observations.
    # Reverse the sign so higher means more anomalous.

    scores = -np.asarray(
        model.score_samples(X),
        dtype=np.float64
    )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Invalid anomaly scores detected."
        )

    return scores


def get_seen_pattern_mask(X_train, X_test):

    # Identify test observations with feature
    # patterns that also occur in the training data.

    training_patterns = {
        tuple(row) for row in X_train
    }

    return np.array([
        tuple(row) in training_patterns
        for row in X_test
    ], dtype=bool)


def run_single_experiment(
    model_name,
    model,
    X_train,
    X_validation,
    X_test,
    y_validation,
    y_test,
    seen_mask,
    seed,
    representation,
    contamination
):

    print("\n" + "-" * 65)
    print("Algorithm:", model_name)
    print("Random seed:", seed)
    print("Representation:", representation)
    print("Training contamination:", contamination)
    print("-" * 65)

    # 1. Fit the model without ground-truth labels
    start = time.perf_counter()

    model.fit(X_train)

    training_time = time.perf_counter() - start

    # 2. Calculate validation anomaly scores
    start = time.perf_counter()

    validation_scores = get_anomaly_scores(
        model,
        X_validation
    )

    # Use a common validation alert-budget policy
    threshold = float(
        np.quantile(
            validation_scores,
            1 - ALERT_RATE
        )
    )

    calibration_time = time.perf_counter() - start

    validation_predictions = (
        validation_scores > threshold
    ).astype(np.int8)

    # 3. Calculate testing anomaly scores
    start = time.perf_counter()

    test_scores = get_anomaly_scores(
        model,
        X_test
    )

    test_predictions = (
        test_scores > threshold
    ).astype(np.int8)

    detection_time = time.perf_counter() - start

    # 4. Evaluate model performance
    metrics = evaluate_model(
        y_test,
        test_predictions,
        test_scores
    )

    # Evaluate validation performance for reporting
    # only, not for selecting the threshold.
    validation_metrics = evaluate_model(
        y_validation,
        validation_predictions,
        validation_scores
    )

    # 5. Record experimental configuration
    result = {
        "Algorithm": model_name,

        "Seed": seed,

        "Representation": representation,

        "ContaminationPercentage": contamination,

        "TrainingSize": len(X_train),

        "ValidationSize": len(X_validation),

        "TestingSize": len(X_test),

        "Threshold": threshold,

        "NominalAlertRate": ALERT_RATE,

        "ValidationAlertPercentage": float(
            validation_predictions.mean() * 100
        ),

        "ValidationF1Score": (
            validation_metrics["F1Score"]
        ),

        "TrainingTimeSeconds": training_time,

        "CalibrationTimeSeconds": calibration_time,

        "DetectionTimeSeconds": detection_time,

        "DetectionTimePerSessionMs": (
            detection_time / len(X_test) * 1000
        ),

        "UniqueValidationScores": len(
            np.unique(validation_scores)
        ),

        "UniqueTestScores": len(
            np.unique(test_scores)
        ),

        "ValidationThresholdTies": int(
            (validation_scores == threshold).sum()
        ),

        "TestThresholdTies": int(
            (test_scores == threshold).sum()
        ),

        "SeenPatternSessions": int(seen_mask.sum()),

        "UnseenPatternSessions": int(
            (~seen_mask).sum()
        ),

        "TestPatternOverlapPercentage": float(
            seen_mask.mean() * 100
        )
    }

    result.update(metrics)

    # 6. Evaluate seen and unseen patterns separately
    subgroup_results = []

    for group_name, mask in [
        ("Seen", seen_mask),
        ("Unseen", ~seen_mask)
    ]:

        if not mask.any():
            continue

        subgroup_metrics = evaluate_model(
            y_test[mask],
            test_predictions[mask],
            test_scores[mask]
        )

        subgroup_record = {
            "Algorithm": model_name,
            "Seed": seed,
            "Representation": representation,
            "ContaminationPercentage": contamination,
            "PatternGroup": group_name,
            "Sessions": int(mask.sum()),
            "NormalSessions": int(
                (y_test[mask] == 0).sum()
            ),
            "AnomalySessions": int(
                (y_test[mask] == 1).sum()
            )
        }

        subgroup_record.update(subgroup_metrics)

        subgroup_results.append(subgroup_record)

    # 7. Display important results
    print(f"Threshold: {threshold:.8f}")

    print(
        "Validation alert percentage:",
        f"{result['ValidationAlertPercentage']:.4f}%"
    )

    print(f"Accuracy: {metrics['Accuracy']:.4f}")

    print(f"Precision: {metrics['Precision']:.4f}")

    print(f"Recall: {metrics['Recall']:.4f}")

    print(f"F1-score: {metrics['F1Score']:.4f}")

    print(f"ROC-AUC: {metrics['ROCAUC']:.4f}")

    print(
        "Average precision:",
        f"{metrics['AveragePrecision']:.4f}"
    )

    print(
        "False-positive rate:",
        f"{metrics['FalsePositiveRate']:.4f}"
    )

    print(
        "False-negative rate:",
        f"{metrics['FalseNegativeRate']:.4f}"
    )

    print(
        "Predicted anomalies:",
        metrics["PredictedAnomalies"]
    )

    print(
        "True positives:",
        metrics["TruePositives"]
    )

    print(
        "False positives:",
        metrics["FalsePositives"]
    )

    print(
        "True negatives:",
        metrics["TrueNegatives"]
    )

    print(
        "False negatives:",
        metrics["FalseNegatives"]
    )

    print(
        f"Training time: {training_time:.4f} seconds"
    )

    print(
        f"Detection time: {detection_time:.4f} seconds"
    )

    print("\nPattern-level evaluation:")

    for record in subgroup_results:

        print(
            f"{record['PatternGroup']}: "
            f"Sessions={record['Sessions']}, "
            f"Anomalies={record['AnomalySessions']}, "
            f"F1={record['F1Score']:.4f}, "
            f"Recall={record['Recall']:.4f}"
        )

    return result, subgroup_results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run three initial baseline experiments."
    )

    args = parser.parse_args()

    print("=" * 65)
    print("HDFS ANOMALY DETECTION EXPERIMENTS")
    print("=" * 65)

    # 1. Select pilot or full experimental configuration
    if args.pilot:

        seeds = [42]
        contaminations = [0]
        representations = ["Raw"]

        output_name = "pilot_results.csv"

        subgroup_name = "pilot_pattern_results.csv"

        print("Mode: PILOT EXPERIMENT")

    else:

        seeds = RANDOM_SEEDS
        contaminations = CONTAMINATION_LEVELS
        representations = REPRESENTATIONS

        output_name = "experiment_results.csv"

        subgroup_name = "pattern_results.csv"

        print("Mode: FULL EXPERIMENT")

    # 2. Load prepared feature matrices
    with np.load(
        DATA_DIR / "prepared_features.npz",
        allow_pickle=False
    ) as dataset:

        feature_matrices = {
            "Raw": dataset["X_raw"],
            "Normalized": dataset["X_normalized"]
        }

        y = dataset["y"]

    results = []

    all_subgroup_results = []

    total_runs = (
        len(seeds)
        * len(contaminations)
        * len(representations)
        * 3
    )

    completed_runs = 0

    total_start = time.perf_counter()

    # 3. Execute all selected experimental scenarios
    with threadpool_limits(limits=2):

        for seed in seeds:

            for contamination in contaminations:

                split_file = SPLIT_DIR / (
                    f"seed_{seed}_"
                    f"contamination_{contamination}.npz"
                )

                with np.load(
                    split_file,
                    allow_pickle=False
                ) as split:

                    train_indices = (
                        split["train_indices"]
                    )

                    validation_indices = (
                        split["validation_indices"]
                    )

                    test_indices = (
                        split["test_indices"]
                    )

                y_validation = y[validation_indices]

                y_test = y[test_indices]

                for representation in representations:

                    X = feature_matrices[
                        representation
                    ]

                    X_train = X[train_indices]

                    X_validation = X[
                        validation_indices
                    ]

                    X_test = X[test_indices]

                    seen_mask = get_seen_pattern_mask(
                        X_train,
                        X_test
                    )

                    models = get_models(seed)

                    for model_name, model in models.items():

                        result, subgroup_results = (
                            run_single_experiment(
                                model_name,
                                model,
                                X_train,
                                X_validation,
                                X_test,
                                y_validation,
                                y_test,
                                seen_mask,
                                seed,
                                representation,
                                contamination
                            )
                        )

                        results.append(result)

                        all_subgroup_results.extend(
                            subgroup_results
                        )

                        completed_runs += 1

                        # Save after every experiment
                        # to preserve completed results.
                        pd.DataFrame(results).to_csv(
                            METRICS_DIR / output_name,
                            index=False
                        )

                        pd.DataFrame(
                            all_subgroup_results
                        ).to_csv(
                            METRICS_DIR / subgroup_name,
                            index=False
                        )

                        print(
                            f"\nProgress: "
                            f"{completed_runs}/{total_runs}"
                        )

    # 4. Display final experiment summary
    total_time = (
        time.perf_counter() - total_start
    )

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("EXPERIMENTS COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("Completed experiments:", completed_runs)

    print(
        f"Total execution time: "
        f"{total_time:.2f} seconds"
    )

    print("\nPerformance summary:")

    columns = [
        "Algorithm",
        "Seed",
        "Representation",
        "ContaminationPercentage",
        "Accuracy",
        "Precision",
        "Recall",
        "F1Score",
        "ROCAUC",
        "AveragePrecision",
        "FalsePositiveRate",
        "TrainingTimeSeconds",
        "DetectionTimeSeconds"
    ]

    print(
        results_df[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nResults saved to:")

    print(METRICS_DIR / output_name)

    print(METRICS_DIR / subgroup_name)


if __name__ == "__main__":
    main()
