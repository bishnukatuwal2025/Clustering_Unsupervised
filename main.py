import sys
from pathlib import Path

# Ensure Python can find the src package
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

from src.config import (
    DATA_PATH,
    PROCESSED_DIR,
    MODELS_DIR,
    FEATURES_2D,
    FEATURES_3D,
    K_RANGE,
    DEFAULT_2D_K,
    DEFAULT_3D_K,
    CLUSTERED_2D_PATH,
    CLUSTERED_3D_PATH,
    KMEANS_2D_PATH,
    KMEANS_3D_PATH,
)
from src.logger import setup_logger
from src.data_loader import load_data
from src.clustering import train_kmeans, assign_clusters
from src.evaluation import calculate_wcss, calculate_silhouette, merge_evaluation_results
from src.artifacts import save_dataframe, save_model

logger = setup_logger(__name__)


def main():
    try:
        # Create folders if they do not exist
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        logger.info("Starting clustering pipeline")

        # Load dataset
        df = load_data(DATA_PATH)

        # -----------------------------
        # 2-feature notebook flow
        # -----------------------------
        logger.info("Running 2-feature clustering workflow")
        model_2d = train_kmeans(df, FEATURES_2D, DEFAULT_2D_K)
        clustered_2d = assign_clusters(df, model_2d, FEATURES_2D)

        wcss_2d = calculate_wcss(df, FEATURES_2D, K_RANGE)
        sil_2d = calculate_silhouette(df, FEATURES_2D, K_RANGE)
        evaluation_2d = merge_evaluation_results(wcss_2d, sil_2d)

        # -----------------------------
        # 3-feature notebook flow
        # -----------------------------
        logger.info("Running 3-feature clustering workflow")
        model_3d = train_kmeans(df, FEATURES_3D, DEFAULT_3D_K)
        clustered_3d = assign_clusters(df, model_3d, FEATURES_3D)

        wcss_3d = calculate_wcss(df, FEATURES_3D, K_RANGE)
        sil_3d = calculate_silhouette(df, FEATURES_3D, K_RANGE)
        evaluation_3d = merge_evaluation_results(wcss_3d, sil_3d)

        # -----------------------------
        # Save outputs
        # -----------------------------
        save_dataframe(clustered_2d, CLUSTERED_2D_PATH)
        save_dataframe(clustered_3d, CLUSTERED_3D_PATH)

        save_model(model_2d, KMEANS_2D_PATH)
        save_model(model_3d, KMEANS_3D_PATH)

        logger.info("Pipeline completed successfully")

        print("Pipeline completed successfully.\n")

        print("2-feature evaluation:")
        print(evaluation_2d)
        print("\nNotebook-style conclusion: best k = 5 for 2 features")

        print("\n3-feature evaluation:")
        print(evaluation_3d)
        print("\nNotebook-style conclusion: best k = 6 for 3 features")

    except Exception as exc:
        logger.exception("Pipeline failed")
        raise exc


if __name__ == "__main__":
    main()