"""Machine learning models, evaluation metrics, and clustering for Student Performance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


@dataclass
class ModelResult:
    """Trained pipeline and evaluation artifacts for a single classifier."""

    name: str
    pipeline: Pipeline
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    cv_accuracy: float
    confusion_matrix: np.ndarray
    class_names: list[str]
    roc_fpr: np.ndarray | None
    roc_tpr: np.ndarray | None
    feature_importance: pd.DataFrame


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create a ColumnTransformer scaling numeric features and one-hot encoding categoricals."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def _extract_feature_importance(pipeline: Pipeline, model_name: str) -> pd.DataFrame:
    """Extract normalized feature importances or absolute coefficients from a fitted pipeline."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]

    if hasattr(clf, "feature_importances_"):
        scores = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_, dtype=float)
        scores = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        scores = np.zeros(len(clean_names))

    total = scores.sum()
    if total > 0:
        scores = scores / total

    df_imp = pd.DataFrame({"feature": clean_names, "importance": scores})
    return df_imp.sort_values("importance", ascending=False).reset_index(drop=True)


def train_and_evaluate_models(
    df: pd.DataFrame,
    include_prior_grades: bool = True,
    test_size: float = 0.2,
    random_state: int = 42,
    lr_c: float = 1.0,
    dt_max_depth: int = 6,
    rf_n_estimators: int = 150,
    rf_max_depth: int = 10,
) -> tuple[dict[str, ModelResult], pd.DataFrame, list[str], LabelEncoder]:
    """Train Logistic Regression, Decision Tree, and Random Forest and compare metrics."""
    drop_cols = ["performance_label", "G3"]
    if not include_prior_grades:
        drop_cols.extend([c for c in ("G1", "G2") if c in df.columns])

    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].copy()
    y_raw = df["performance_label"].astype(str)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = label_encoder.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    classifiers: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(alpha=1.0 / lr_c, max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=dt_max_depth, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=rf_n_estimators, max_depth=rf_max_depth, random_state=random_state
        ),
    }

    results: dict[str, ModelResult] = {}
    summary_rows: list[dict[str, Any]] = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    is_binary = len(class_names) == 2
    pos_label = class_names.index("Pass") if is_binary and "Pass" in class_names else 1

    for name, clf in classifiers.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X)),
                ("classifier", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")

        avg_mode = "binary" if is_binary else "weighted"
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average=avg_mode, pos_label=pos_label if is_binary else 1, zero_division=0))
        rec = float(recall_score(y_test, y_pred, average=avg_mode, pos_label=pos_label if is_binary else 1, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average=avg_mode, pos_label=pos_label if is_binary else 1, zero_division=0))

        roc_auc: float | None = None
        roc_fpr: np.ndarray | None = None
        roc_tpr: np.ndarray | None = None
        if hasattr(pipe, "predict_proba"):
            y_proba = pipe.predict_proba(X_test)
            if is_binary:
                pos_probs = y_proba[:, pos_label]
                roc_auc = float(roc_auc_score((y_test == pos_label).astype(int), pos_probs))
                roc_fpr, roc_tpr, _ = roc_curve((y_test == pos_label).astype(int), pos_probs)
            else:
                roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted"))

        cm = confusion_matrix(y_test, y_pred)
        feat_imp = _extract_feature_importance(pipe, name)

        results[name] = ModelResult(
            name=name,
            pipeline=pipe,
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1=f1,
            roc_auc=roc_auc,
            cv_accuracy=float(cv_scores.mean()),
            confusion_matrix=cm,
            class_names=class_names,
            roc_fpr=roc_fpr,
            roc_tpr=roc_tpr,
            feature_importance=feat_imp,
        )

        summary_rows.append(
            {
                "Algorithm": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "ROC-AUC": roc_auc if roc_auc is not None else np.nan,
                "5-Fold CV Accuracy": float(cv_scores.mean()),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    return results, summary_df, feature_cols, label_encoder


def run_kmeans_clustering(
    df: pd.DataFrame, n_clusters: int = 3, random_state: int = 42
) -> tuple[pd.DataFrame, float, pd.DataFrame, pd.DataFrame]:
    """Run K-Means clustering on numeric student features and project to 2D via PCA."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    X_num = df[num_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = kmeans.fit_predict(X_scaled)
    sil_score = float(silhouette_score(X_scaled, labels)) if n_clusters > 1 else 0.0

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)

    clustered_df = df.copy()
    clustered_df["Cluster"] = [f"Cluster {lbl}" for lbl in labels]
    clustered_df["PCA_1"] = coords[:, 0]
    clustered_df["PCA_2"] = coords[:, 1]

    # Elbow curve for k = 2..7
    elbow_rows = []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        km.fit(X_scaled)
        elbow_rows.append({"k": k, "Inertia": float(km.inertia_)})
    elbow_df = pd.DataFrame(elbow_rows)

    # Cluster summary profiles
    profile_cols = [c for c in ["G3", "G2", "G1", "studytime", "failures", "absences", "age"] if c in clustered_df.columns]
    if not profile_cols:
        profile_cols = num_cols[:6]
    profile_df = clustered_df.groupby("Cluster")[profile_cols].mean().round(2).reset_index()
    profile_df["Students"] = clustered_df.groupby("Cluster").size().values
    if "performance_label" in clustered_df.columns and "Pass" in clustered_df["performance_label"].values:
        pass_rates = (
            clustered_df.groupby("Cluster")["performance_label"]
            .apply(lambda s: round((s == "Pass").mean() * 100, 1))
            .values
        )
        profile_df["Pass Rate (%)"] = pass_rates

    return clustered_df, sil_score, elbow_df, profile_df
