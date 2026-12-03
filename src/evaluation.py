
"""
SE 512: Data Mining for Software Engineering

Purpose:
Calculate performance metrics for anomaly detection algorithms.
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def evaluate_model(y_true, y_pred, anomaly_scores):

    # Calculate confusion matrix values
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Calculate false-positive rate
    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else np.nan
    )

    # Calculate false-negative rate
    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else np.nan
    )

    # Check whether both classes are available
    has_both_classes = len(np.unique(y_true)) == 2

    # Store evaluation metrics
    results = {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "F1Score": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "ROCAUC": (
            roc_auc_score(y_true, anomaly_scores)
            if has_both_classes
            else np.nan
        ),

        "AveragePrecision": (
            average_precision_score(
                y_true, anomaly_scores
            )
            if has_both_classes
            else np.nan
        ),

        "FalsePositiveRate": false_positive_rate,

        "FalseNegativeRate": false_negative_rate,

        "TrueNegatives": int(tn),

        "FalsePositives": int(fp),

        "FalseNegatives": int(fn),

        "TruePositives": int(tp),

        "PredictedAnomalies": int(y_pred.sum()),

        "PredictedAnomalyPercentage": float(
            y_pred.mean() * 100
        )
    }

    return results
