import sys
from pathlib import Path

# Add project root to Python path so Streamlit can find src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import streamlit as st

from src.config import (
    DATA_PATH,
    PAIRPLOT_FEATURES,
    FEATURES_2D,
    FEATURES_3D,
    K_RANGE,
    DEFAULT_2D_K,
    DEFAULT_3D_K,
)
from src.data_loader import load_data
from src.eda import (
    get_head,
    get_shape,
    get_descriptive_stats,
    get_pearson_corr,
    get_spearman_corr,
    create_pairplot,
    create_cluster_scatterplot,
)
from src.clustering import (
    train_kmeans,
    assign_clusters,
    get_cluster_centers,
    get_cluster_labels,
)
from src.evaluation import (
    calculate_wcss,
    calculate_silhouette,
    merge_evaluation_results,
)
from src.utils import create_line_plot

st.set_page_config(page_title="Clustering Algorithms", layout="wide")

st.title("Clustering Algorithms")
st.header("Mall Customer Segmentation Model")

df = load_data(DATA_PATH)

st.subheader("Project Scope")
st.write(
    "This project uses KMeans clustering to segment mall customers based on their characteristics. "
    "The notebook first studies a 2-feature model using Annual_Income and Spending_Score, then extends "
    "the analysis to 3 features: Age, Annual_Income, and Spending_Score."
)

st.subheader("Data Dictionary")
st.markdown("- **Customer_ID**: Unique ID assigned to the customer")
st.markdown("- **Gender**: Gender of the customer")
st.markdown("- **Age**: Age of the customer")
st.markdown("- **Annual_Income**: Annual income of the customer in 1000 dollars")
st.markdown("- **Spending_Score**: Score between 1 and 100 based on spending behavior")

tab1, tab2, tab3 = st.tabs(["EDA", "2-Feature Clustering", "3-Feature Clustering"])

with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(get_head(df))
    st.write("Shape:", get_shape(df))

    st.subheader("Descriptive Statistics")
    st.dataframe(get_descriptive_stats(df))

    st.subheader("Pearson Correlation")
    st.dataframe(get_pearson_corr(df))

    st.subheader("Spearman Correlation")
    st.dataframe(get_spearman_corr(df))

    st.subheader("Pairplot")
    st.pyplot(create_pairplot(df, PAIRPLOT_FEATURES))

    st.info(
        "Notebook observation: Spending score tends to be higher for many customers between ages 20 to 40, "
        "and lower for many customers beyond 40."
    )

with tab2:
    st.subheader("2-Feature KMeans")
    st.write("Notebook features: `Annual_Income` and `Spending_Score`")

    selected_k_2d = st.slider("Choose k for 2-feature clustering", 3, 8, DEFAULT_2D_K)

    model_2d = train_kmeans(df, FEATURES_2D, selected_k_2d)
    clustered_2d = assign_clusters(df, model_2d, FEATURES_2D)
    centers_2d = get_cluster_centers(model_2d)

    st.pyplot(
        create_cluster_scatterplot(
            clustered_2d,
            "Annual_Income",
            "Spending_Score",
            centers_2d,
        )
    )

    st.subheader("Cluster Centers")
    st.write(centers_2d)

    st.subheader("Cluster Labels")
    st.write(get_cluster_labels(model_2d))

    st.subheader("Sample Rows")
    st.dataframe(clustered_2d.sample(5))

    st.subheader("Cluster Counts")
    st.dataframe(
        clustered_2d["Cluster"].value_counts().rename_axis("Cluster").reset_index(name="count")
    )

    st.subheader("Elbow Method")
    wcss_2d = calculate_wcss(df, FEATURES_2D, K_RANGE)
    st.dataframe(wcss_2d)
    st.pyplot(
        create_line_plot(
            wcss_2d,
            "cluster",
            "WCSS_Score",
            "Elbow Plot",
            "No. of clusters",
            "WSS Score",
        )
    )

    st.subheader("Silhouette Measure")
    sil_2d = calculate_silhouette(df, FEATURES_2D, K_RANGE)
    merged_2d = merge_evaluation_results(wcss_2d, sil_2d)
    st.dataframe(merged_2d)
    st.pyplot(
        create_line_plot(
            merged_2d,
            "cluster",
            "Silhouette_Score",
            "Silhouette Plot",
            "No. of clusters",
            "Silhouette Score",
        )
    )

    st.success("Notebook conclusion: Both Elbow and Silhouette methods support k = 5 for the 2-feature model.")

with tab3:
    st.subheader("3-Feature KMeans")
    st.write("Notebook features: `Age`, `Annual_Income`, and `Spending_Score`")

    selected_k_3d = st.slider("Choose k for 3-feature clustering", 3, 8, DEFAULT_3D_K)

    model_3d = train_kmeans(df, FEATURES_3D, selected_k_3d)
    clustered_3d = assign_clusters(df, model_3d, FEATURES_3D)

    st.subheader("Silhouette Measure")
    sil_3d = calculate_silhouette(df, FEATURES_3D, K_RANGE)
    st.dataframe(sil_3d)
    st.pyplot(
        create_line_plot(
            sil_3d,
            "cluster",
            "Silhouette_Score",
            "Silhouette Plot",
            "cluster",
            "Silhouette_Score",
        )
    )

    st.subheader("Elbow Method")
    wcss_3d = calculate_wcss(df, FEATURES_3D, K_RANGE)
    st.dataframe(wcss_3d)
    st.pyplot(
        create_line_plot(
            wcss_3d,
            "cluster",
            "WCSS_Score",
            "Elbow Plot",
            "No. of clusters",
            "WSS Score",
        )
    )

    st.success("Notebook conclusion: With 3 features, the optimal value of k = 6.")