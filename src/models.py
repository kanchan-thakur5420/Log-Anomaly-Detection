from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


def get_models(seed=42):

    # Tree-based anomaly detection
    isolation_forest = IsolationForest(
        n_estimators=100,
        max_samples=256,
        contamination="auto",
        random_state=seed,
        n_jobs=2
    )

    # Density-based anomaly detection
    local_outlier_factor = LocalOutlierFactor(
        n_neighbors=20,
        metric="euclidean",
        contamination="auto",
        novelty=True,
        n_jobs=2
    )

    # Boundary-based anomaly detection
    one_class_svm = OneClassSVM(
        kernel="rbf",
        nu=0.03,
        gamma="scale",
        cache_size=512
    )

    return {
        "Isolation Forest": isolation_forest,
        "Local Outlier Factor": local_outlier_factor,
        "One-Class SVM": one_class_svm
    }
