import joblib
import pandas as pd
from src.logger import setup_logger

logger = setup_logger(__name__)


def save_dataframe(df: pd.DataFrame, path):
    df.to_csv(path, index=False)
    logger.info("Saved dataframe to %s | shape=%s", path, df.shape)


def save_model(model, path):
    joblib.dump(model, path)
    logger.info("Saved model to %s", path)


def load_model(path):
    model = joblib.load(path)
    logger.info("Loaded model from %s", path)
    return model