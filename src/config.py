from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "mall_customers.csv"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

CLUSTERED_2D_PATH = PROCESSED_DIR / "clustered_customers_2d.csv"
CLUSTERED_3D_PATH = PROCESSED_DIR / "clustered_customers_3d.csv"

KMEANS_2D_PATH = MODELS_DIR / "kmeans_2d.pkl"
KMEANS_3D_PATH = MODELS_DIR / "kmeans_3d.pkl"

PAIRPLOT_FEATURES = ["Age", "Annual_Income", "Spending_Score"]
FEATURES_2D = ["Annual_Income", "Spending_Score"]
FEATURES_3D = ["Age", "Annual_Income", "Spending_Score"]

K_RANGE = range(3, 9)

RANDOM_STATE = 42
DEFAULT_2D_K = 5
DEFAULT_3D_K = 6