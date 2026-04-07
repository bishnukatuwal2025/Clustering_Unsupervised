import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.logger import setup_logger

logger = setup_logger(__name__)

def preprocess_data(df: pd.DataFrame, feature_cols: list):
    try:
        clean_df = df.copy()
        clean_df = clean_df[feature_cols].dropna()

        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(clean_df)

        logger.info(f"Preprocessed data | shape={clean_df.shape}")
        return clean_df, scaled_data, scaler
    except Exception as e:
        logger.exception("Error during preprocessing")
        raise e