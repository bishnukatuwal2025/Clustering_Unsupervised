import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.config import RANDOM_STATE
from src.logger import setup_logger

logger = setup_logger(__name__)


def calculate_wcss(df: pd.DataFrame, feature_cols: list[str], k_range) -> pd.DataFrame:
    rows = []

    for k in k_range:
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )
        model.fit(df[feature_cols])

        rows.append({
            "cluster": k,
            "WCSS_Score": model.inertia_
        })

    result = pd.DataFrame(rows)
    logger.info("Calculated WCSS scores for features=%s", feature_cols)
    return result


def calculate_silhouette(df: pd.DataFrame, feature_cols: list[str], k_range) -> pd.DataFrame:
    rows = []

    for k in k_range:
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )
        labels = model.fit_predict(df[feature_cols])
        score = silhouette_score(df[feature_cols], labels)

        rows.append({
            "cluster": k,
            "Silhouette_Score": score
        })

    result = pd.DataFrame(rows)
    logger.info("Calculated silhouette scores for features=%s", feature_cols)
    return result


def merge_evaluation_results(wcss_df: pd.DataFrame, sil_df: pd.DataFrame) -> pd.DataFrame:
    return wcss_df.merge(sil_df, on="cluster", how="left")