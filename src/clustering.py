import pandas as pd
from sklearn.cluster import KMeans
from src.logger import setup_logger
from src.config import RANDOM_STATE

logger = setup_logger(__name__)


def train_kmeans(df: pd.DataFrame, feature_cols: list[str], n_clusters: int):
    try:
        model = KMeans(
            n_clusters=n_clusters,
            random_state=RANDOM_STATE,
            n_init=10
        )
        model.fit(df[feature_cols])
        logger.info(
            "Trained KMeans | features=%s | k=%s | inertia=%.4f",
            feature_cols,
            n_clusters,
            model.inertia_
        )
        return model
    except Exception as exc:
        logger.exception("KMeans training failed")
        raise exc


def assign_clusters(df: pd.DataFrame, model: KMeans, feature_cols: list[str]) -> pd.DataFrame:
    result = df.copy()
    result["Cluster"] = model.predict(result[feature_cols])
    return result


def get_cluster_centers(model: KMeans):
    return model.cluster_centers_


def get_cluster_labels(model: KMeans):
    return model.labels_