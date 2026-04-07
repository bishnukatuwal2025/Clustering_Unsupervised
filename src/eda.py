import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def get_head(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    return df.head(n)


def get_shape(df: pd.DataFrame) -> tuple[int, int]:
    return df.shape


def get_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    return df.describe()


def get_pearson_corr(df: pd.DataFrame) -> pd.DataFrame:
    return df.corr(numeric_only=True)


def get_spearman_corr(df: pd.DataFrame) -> pd.DataFrame:
    return df.corr(numeric_only=True, method="spearman")


def create_pairplot(df: pd.DataFrame, columns: list[str]):
    pair_grid = sns.pairplot(df[columns])
    return pair_grid.fig


def create_cluster_scatterplot(df: pd.DataFrame, x_col: str, y_col: str, centers):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        x=x_col,
        y=y_col,
        data=df,
        hue="Cluster",
        palette="colorblind",
        ax=ax
    )
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        c="black",
        s=200,
        alpha=0.5
    )
    ax.set_title(f"{x_col} vs {y_col} Clusters")
    return fig