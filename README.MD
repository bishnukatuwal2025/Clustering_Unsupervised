# Mall Customer Segmentation using KMeans Clustering
http://localhost:8501/
## Project Overview
This project modularizes a Jupyter Notebook solution for Mall Customer Segmentation into a clean VS Code project. The original notebook used KMeans clustering to identify customer groups based on customer attributes.

The project includes:
- exploratory data analysis
- 2-feature clustering using Annual_Income and Spending_Score
- 3-feature clustering using Age, Annual_Income, and Spending_Score
- Elbow Method and Silhouette Measure for selecting the optimal number of clusters
- Streamlit app for interactive presentation
- logging, testing, and reusable modules

## Notebook Findings Reflected in This Project
- Using 2 features (`Annual_Income`, `Spending_Score`), both Elbow and Silhouette supported **k = 5**
- Using 3 features (`Age`, `Annual_Income`, `Spending_Score`), the notebook concluded **k = 6**

## Folder Structure
```text
Clustering_Unsupervised/
├── app/
├── data/
├── logs/
├── models/
├── notebooks/
├── src/
├── tests/
├── README.md
├── requirements.txt
└── main.py

## Installation 
pip install -r requirements.txt

## Run the Pipeline
python main.py

## Run the Streamlit App

streamlit run app/streamlit_app.py

## Run Tests
pytest
