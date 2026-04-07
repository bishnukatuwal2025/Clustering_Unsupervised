import pandas as pd
from src.clustering import train_kmeans, assign_clusters


def test_train_kmeans_and_assign_clusters():
    df = pd.DataFrame({
        "Annual_Income": [15, 16, 17, 80, 81, 82],
        "Spending_Score": [39, 40, 41, 80, 81, 82]
    })

    model = train_kmeans(df, ["Annual_Income", "Spending_Score"], 2)
    result = assign_clusters(df, model, ["Annual_Income", "Spending_Score"])

    assert "Cluster" in result.columns
    assert len(result["Cluster"]) == len(df)