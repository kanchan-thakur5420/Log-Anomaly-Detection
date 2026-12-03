from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


# Define project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
SPLIT_DIR = DATA_DIR / "splits"
METRICS_DIR = ROOT / "results" / "metrics"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# Experimental settings
TRAIN_SIZE = 10000
VALIDATION_SIZE = 5000
TEST_SIZE = 20000

RANDOM_SEEDS = [42, 123, 2026]
CONTAMINATION_LEVELS = [0, 3, 5]


def validate_split(train, validation, test):

    # Ensure no session appears in multiple datasets
    if np.intersect1d(train, validation).size > 0:
        raise ValueError("Training-validation overlap.")

    if np.intersect1d(train, test).size > 0:
        raise ValueError("Training-testing overlap.")

    if np.intersect1d(validation, test).size > 0:
        raise ValueError("Validation-testing overlap.")

    # Ensure each sample contains unique session indices
    for sample in [train, validation, test]:

        if len(np.unique(sample)) != len(sample):
            raise ValueError("Duplicate session indices.")


def calculate_pattern_overlap(X, train, test):

    # Convert identical feature vectors into comparable tuples
    train_patterns = {
        tuple(row) for row in X[train]
    }

    test_patterns = {
        tuple(row) for row in X[test]
    }

    shared_patterns = (
        train_patterns.intersection(test_patterns)
    )

    seen_test_sessions = sum(
        tuple(row) in train_patterns
        for row in X[test]
    )

    return {
        "UniqueTrainPatterns": len(train_patterns),
        "UniqueTestPatterns": len(test_patterns),
        "SharedPatterns": len(shared_patterns),
        "TestSessionsWithSeenPatterns": seen_test_sessions,
        "TestPatternOverlapPercentage": (
            seen_test_sessions / len(test) * 100
        )
    }


def main():

    print("=" * 65)
    print("HDFS EXPERIMENTAL SAMPLING")
    print("=" * 65)

    # 1. Load prepared features
    print("\n[1] Loading prepared dataset...")

    with np.load(
        DATA_DIR / "prepared_features.npz",
        allow_pickle=False
    ) as dataset:

        X_raw = dataset["X_raw"]
        X_normalized = dataset["X_normalized"]
        y = dataset["y"]
        block_ids = dataset["block_ids"]

    print("Raw features:", X_raw.shape)
    print("Normalized features:", X_normalized.shape)
    print("Total labels:", len(y))

    if len(np.unique(block_ids)) != len(block_ids):
        raise ValueError("Duplicate block IDs detected.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Unexpected labels.")

    all_indices = np.arange(len(y))

    summary_records = []

    # 2. Generate samples for each random seed
    for seed in RANDOM_SEEDS:

        print("\n" + "=" * 65)
        print(f"RANDOM SEED: {seed}")
        print("=" * 65)

        rng = np.random.default_rng(seed)

        # 3. Reserve a stratified testing dataset
        remaining, test_indices = train_test_split(
            all_indices,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=seed
        )

        # 4. Reserve a stratified validation dataset
        train_pool, validation_indices = train_test_split(
            remaining,
            test_size=VALIDATION_SIZE,
            stratify=y[remaining],
            random_state=seed
        )

        print("\nValidation dataset")
        print("Total:", len(validation_indices))
        print(
            "Normal:",
            int((y[validation_indices] == 0).sum())
        )
        print(
            "Anomalous:",
            int((y[validation_indices] == 1).sum())
        )

        print("\nTesting dataset")
        print("Total:", len(test_indices))
        print(
            "Normal:",
            int((y[test_indices] == 0).sum())
        )
        print(
            "Anomalous:",
            int((y[test_indices] == 1).sum())
        )

        # 5. Separate the training pool by class
        normal_pool = train_pool[
            y[train_pool] == 0
        ]

        anomaly_pool = train_pool[
            y[train_pool] == 1
        ]

        # Shuffle once to create nested contamination samples
        normal_pool = rng.permutation(normal_pool)
        anomaly_pool = rng.permutation(anomaly_pool)

        # 6. Generate controlled contamination scenarios
        for contamination in CONTAMINATION_LEVELS:

            print("\n" + "-" * 65)
            print(f"CONTAMINATION: {contamination}%")
            print("-" * 65)

            anomaly_count = (
                TRAIN_SIZE * contamination // 100
            )

            normal_count = TRAIN_SIZE - anomaly_count

            selected_normal = normal_pool[:normal_count]

            selected_anomaly = anomaly_pool[:anomaly_count]

            train_indices = np.concatenate([
                selected_normal,
                selected_anomaly
            ])

            train_indices = rng.permutation(train_indices)

            # 7. Validate sample sizes and labels
            assert len(train_indices) == TRAIN_SIZE
            assert len(validation_indices) == VALIDATION_SIZE
            assert len(test_indices) == TEST_SIZE

            assert int(
                (y[train_indices] == 1).sum()
            ) == anomaly_count

            validate_split(
                train_indices,
                validation_indices,
                test_indices
            )

            actual_contamination = (
                y[train_indices].mean() * 100
            )

            print("Training sessions:", len(train_indices))
            print("Normal sessions:", normal_count)
            print("Anomalous sessions:", anomaly_count)

            print(
                f"Actual contamination: "
                f"{actual_contamination:.2f}%"
            )

            print("Session overlap check: Passed")

            # 8. Save reproducible sample indices
            filename = (
                f"seed_{seed}_"
                f"contamination_{contamination}.npz"
            )

            np.savez_compressed(
                SPLIT_DIR / filename,
                train_indices=train_indices,
                validation_indices=validation_indices,
                test_indices=test_indices
            )

            # 9. Measure repeated pattern overlap
            representations = {
                "Raw": X_raw,
                "Normalized": X_normalized
            }

            for representation, X in representations.items():

                overlap = calculate_pattern_overlap(
                    X,
                    train_indices,
                    test_indices
                )

                print(f"\n{representation} feature patterns:")

                for key, value in overlap.items():
                    print(f"{key}: {value}")

                # Record experimental sampling statistics
                record = {
                    "Seed": seed,
                    "Representation": representation,
                    "ContaminationPercentage": contamination,
                    "TrainSize": len(train_indices),
                    "TrainNormal": normal_count,
                    "TrainAnomaly": anomaly_count,
                    "ValidationSize": len(validation_indices),
                    "ValidationNormal": int(
                        (y[validation_indices] == 0).sum()
                    ),
                    "ValidationAnomaly": int(
                        (y[validation_indices] == 1).sum()
                    ),
                    "TestSize": len(test_indices),
                    "TestNormal": int(
                        (y[test_indices] == 0).sum()
                    ),
                    "TestAnomaly": int(
                        (y[test_indices] == 1).sum()
                    ),
                    "SessionOverlap": 0
                }

                record.update(overlap)

                summary_records.append(record)

            print("\nSaved:", filename)

    # 10. Save sampling summary
    summary = pd.DataFrame(summary_records)

    summary.to_csv(
        METRICS_DIR / "sampling_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("EXPERIMENTAL SAMPLING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nTotal saved data splits:", len(
        RANDOM_SEEDS
    ) * len(CONTAMINATION_LEVELS))

    print("Experimental data configurations:", len(summary))

    print("Planned algorithm runs:", len(summary) * 3)

    print("\nSampling summary:")

    print(
        summary[
            [
                "Seed",
                "Representation",
                "ContaminationPercentage",
                "TrainSize",
                "ValidationSize",
                "TestSize",
                "TestPatternOverlapPercentage"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nData splits saved in:")
    print(SPLIT_DIR)

    print("\nSampling statistics saved in:")
    print(METRICS_DIR / "sampling_summary.csv")


if __name__ == "__main__":
    main()
