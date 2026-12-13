# 🎓 Student Performance Analytics & ML Dashboard

An interactive **Streamlit** dashboard for end-to-end student performance analysis, data cleaning, exploratory visualizations, K-Means clustering, and machine learning model comparison.

## Features

1. **Dataset Sources & Upload**
   - Built-in **UCI Machine Learning Repository** Student Performance datasets (`student-mat.csv`, `student-por.csv`, and combined).
   - Supports uploading any custom student CSV file.
   - Reference links to **Kaggle**, **OpenML**, **Hugging Face**, **UCI**, and **data.gov.in**.

2. **Dataset Cleaning & Preprocessing**
   - Whitespace trimming, duplicate removal, median/mode missing value imputation, and 1.5× IQR outlier capping.
   - Binary (`Pass / Fail`) and Multi-class (`Low / Medium / High`) target modes.
   - Downloadable cleaned CSV.

3. **Data Visualizations (EDA)**
   - **Pie Charts**, **Histograms / Distributions**, **Box Plots**, **Scatter Plots**, and **Correlation Heatmap**.

4. **Clustering Analysis**
   - **K-Means Clustering** with interactive `k` slider, **Silhouette Score**, **2D PCA Scatter Plot**, **Elbow Method** chart, and **Cluster Summary Profiles**.

5. **ML Model Training & Evaluation Comparison**
   - Trains and compares **Logistic Regression**, **Decision Tree**, and **Random Forest**.
   - Compares **Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, **5-Fold Cross-Validation Accuracy**, **Confusion Matrices**, **ROC Curves**, and **Feature Importances**.
   - Includes a **Live Student Predictor** tab.

## Run Locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy**.
