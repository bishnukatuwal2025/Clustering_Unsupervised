import pandas as pd
from src.logger import setup_logger

logger = setup_logger(__name__)


def load_data(path):
    try:
        df = pd.read_csv(path)
        logger.info("Loaded dataset from %s | shape=%s", path, df.shape)
        return df
    except FileNotFoundError as exc:
        logger.exception("Dataset file not found: %s", path)
        raise exc
    except Exception as exc:
        logger.exception("Unexpected error while loading data")
        raise exc