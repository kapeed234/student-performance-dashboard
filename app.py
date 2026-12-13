"""Student Performance Analytics & ML Comparison Dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_cleaning import clean_dataset, load_dataset
from src.modeling import run_kmeans_clustering, train_and_evaluate_models

st.set_page_config(
    page_title="Student Performance ML Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling polish for KPI cards and headers
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _load_and_clean(
    source_name: str,
    uploaded_bytes: bytes | None,
    uploaded_name: str | None,
    remove_duplicates: bool,
    handle_missing: bool,
    cap_outliers: bool,
    target_mode: str,
):
    if uploaded_bytes is not None:
        import io

        buf = io.BytesIO(uploaded_bytes)
        buf.name = uploaded_name or "uploaded.csv"
        df_raw = load_dataset(source_name, uploaded_file=buf)
    else:
        df_raw = load_dataset(source_name)

    df_clean, report = clean_dataset(
        df_raw,
        remove_duplicates=remove_duplicates,
        handle_missing=handle_missing,
        cap_outliers=cap_outliers,
        target_mode=target_mode,
    )
    return df_raw, df_clean, report


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("🎓 Controls & Pipeline")

dataset_choice = st.sidebar.selectbox(
    "1. Dataset Source",
    [
        "UCI Math (student-mat.csv)",
        "UCI Portuguese (student-por.csv)",
        "UCI Combined (Math + Portuguese)",
        "Upload Custom CSV",
    ],
)

uploaded_file = None
if dataset_choice == "Upload Custom CSV":
    uploaded_file = st.sidebar.file_uploader("Upload a Student CSV", type=["csv"])

target_mode = st.sidebar.radio(
    "Target Classification Mode",
    ["Binary (Pass / Fail)", "Multi-class (Low / Medium / High)"],
)

st.sidebar.subheader("2. Data Cleaning")
remove_duplicates = st.sidebar.checkbox("Remove duplicate rows", value=True)
handle_missing = st.sidebar.checkbox("Impute missing values", value=True)
cap_outliers = st.sidebar.checkbox("Cap outliers (1.5x IQR)", value=True)

st.sidebar.subheader("3. Model Training & Split")
include_prior_grades = st.sidebar.checkbox(
    "Include prior grades (G1, G2)",
    value=True,
    help="Uncheck to predict performance using only demographic & behavioral features.",
)
test_size_pct = st.sidebar.slider("Test Split (%)", min_value=15, max_value=35, value=20, step=5)

with st.sidebar.expander("Hyperparameters", expanded=False):
    lr_c = st.slider("Logistic Regression C", 0.1, 5.0, 1.0, 0.1)
    dt_max_depth = st.slider("Decision Tree max_depth", 2, 15, 6, 1)
    rf_n_estimators = st.slider("Random Forest n_estimators", 50, 300, 150, 25)
    rf_max_depth = st.slider("Random Forest max_depth", 3, 20, 10, 1)

# Load & clean
if dataset_choice == "Upload Custom CSV" and uploaded_file is None:
    st.info("👈 Upload a CSV file in the sidebar, or select one of the built-in UCI Student Performance datasets.")
    st.stop()

df_raw, df_clean, report = _load_and_clean(
    dataset_choice,
    uploaded_file.getvalue() if uploaded_file is not None else None,
    uploaded_file.name if uploaded_file is not None else None,
    remove_duplicates,
    handle_missing,
    cap_outliers,
    target_mode,
)

# ---------------------------------------------------------------------------
# Header & Top KPIs
# ---------------------------------------------------------------------------
st.title("🎓 Student Performance Analytics & ML Dashboard")
st.caption(
    "End-to-end data cleaning, interactive visualizations, K-Means clustering, and model evaluation "
    "(Logistic Regression vs. Decision Tree vs. Random Forest)."
)

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Students (Cleaned)", f"{report.cleaned_rows:,}", f"-{report.duplicates_removed} dups" if report.duplicates_removed else "0 dups")
kpi2.metric("Features", f"{report.cleaned_cols - 1}")
if "G3" in df_clean.columns:
    kpi3.metric("Avg Final Grade (G3)", f"{df_clean['G3'].mean():.2f} / 20")
else:
    kpi3.metric("Numeric Features", f"{len(report.numeric_cols)}")

if "Pass" in df_clean["performance_label"].values:
    pass_rate = (df_clean["performance_label"] == "Pass").mean() * 100
    kpi4.metric("Pass Rate (G3 ≥ 10)", f"{pass_rate:.1f}%")
else:
    top_class = df_clean["performance_label"].value_counts().idxmax()
    kpi4.metric("Top Performance Tier", str(top_class))

kpi5.metric("Missing Values", f"{report.missing_values_after}", f"was {report.missing_values_before}")

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_clean, tab_eda, tab_cluster, tab_models, tab_predict = st.tabs(
    [
        "🧹 Dataset & Cleaning",
        "📊 Data Visualizations",
        "🧩 Clustering (K-Means)",
        "🤖 Model Comparison",
        "🔮 Live Predictor",
    ]
)

# ===========================================================================
# TAB 1: Dataset & Cleaning
# ===========================================================================
with tab_clean:
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.subheader("Cleaning Pipeline Report")
        for idx, step in enumerate(report.steps_applied, start=1):
            st.markdown(f"**{idx}.** {step}")

        summary_stats = pd.DataFrame(
            {
                "Metric": [
                    "Raw Shape",
                    "Cleaned Shape",
                    "Duplicates Removed",
                    "Missing Values (Before → After)",
                    "Outliers Capped (IQR)",
                    "Numeric / Categorical Columns",
                ],
                "Value": [
                    f"{report.raw_rows} rows × {report.raw_cols} cols",
                    f"{report.cleaned_rows} rows × {report.cleaned_cols} cols",
                    str(report.duplicates_removed),
                    f"{report.missing_values_before} → {report.missing_values_after}",
                    str(report.outliers_capped),
                    f"{len(report.numeric_cols)} numeric / {len(report.categorical_cols)} categorical",
                ],
            }
        )
        st.dataframe(summary_stats, use_container_width=True, hide_index=True)

    with col_b:
        st.subheader("Recommended Open Dataset Repositories")
        st.markdown(
            """
            - **UCI ML Repository** (Active default): [archive.ics.uci.edu](https://archive.ics.uci.edu/)
            - **Kaggle**: [kaggle.com](https://www.kaggle.com/)
            - **OpenML**: [openml.org](https://www.openml.org/)
            - **Hugging Face Datasets**: [huggingface.co](https://huggingface.co/)
            - **Open Government Data India**: [data.gov.in](https://www.data.gov.in/)
            """
        )
        csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Cleaned Dataset (CSV)",
            data=csv_bytes,
            file_name="student_performance_cleaned.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.subheader("Cleaned Dataset Preview & Column Audit")
    preview_mode = st.radio("View", ["Cleaned Data (Top 25)", "Raw Data (Top 25)", "Column Types & Missing Audit"], horizontal=True)
    if preview_mode == "Cleaned Data (Top 25)":
        st.dataframe(df_clean.head(25), use_container_width=True)
    elif preview_mode == "Raw Data (Top 25)":
        st.dataframe(df_raw.head(25), use_container_width=True)
    else:
        audit_df = pd.DataFrame(
            {
                "Column": df_clean.columns,
                "Dtype": [str(t) for t in df_clean.dtypes],
                "Non-Null": df_clean.notna().sum().values,
                "Unique Values": df_clean.nunique().values,
                "Sample": [str(df_clean[c].iloc[0]) for c in df_clean.columns],
            }
        )
        st.dataframe(audit_df, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 2: Data Visualizations (Graphs, Pie, Box, Scatter, Correlation Heatmap)
# ===========================================================================
with tab_eda:
    st.subheader("Interactive Exploratory Data Analysis")

    # Row 1: Pie Charts + Bar/Histogram
    c1, c2 = st.columns(2)
    with c1:
        pie_col = st.selectbox(
            "Pie Chart Category",
            ["performance_label"] + report.categorical_cols,
            index=0,
        )
        pie_counts = df_clean[pie_col].value_counts().reset_index()
        pie_counts.columns = [pie_col, "Count"]
        fig_pie = px.pie(
            pie_counts,
            names=pie_col,
            values="Count",
            hole=0.4,
            title=f"Distribution of {pie_col}",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        hist_col = st.selectbox(
            "Histogram / Distribution Feature",
            report.numeric_cols,
            index=report.numeric_cols.index("G3") if "G3" in report.numeric_cols else 0,
        )
        fig_hist = px.histogram(
            df_clean,
            x=hist_col,
            color="performance_label",
            nbins=20,
            barmode="overlay",
            title=f"Distribution of {hist_col} by Performance",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # Row 2: Box Plot + Scatter Plot
    c3, c4 = st.columns(2)
    with c3:
        box_x = st.selectbox(
            "Box Plot Group (X-axis)",
            ["performance_label"] + report.categorical_cols + [c for c in ("studytime", "failures") if c in report.numeric_cols],
            index=0,
        )
        box_y = st.selectbox(
            "Box Plot Value (Y-axis)",
            report.numeric_cols,
            index=report.numeric_cols.index("G3") if "G3" in report.numeric_cols else 0,
        )
        fig_box = px.box(
            df_clean,
            x=box_x,
            y=box_y,
            color=box_x,
            points="outliers",
            title=f"Box Plot: {box_y} across {box_x}",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    with c4:
        sc_cols = report.numeric_cols
        default_x = sc_cols.index("G1") if "G1" in sc_cols else 0
        default_y = sc_cols.index("G3") if "G3" in sc_cols else min(1, len(sc_cols) - 1)
        sc_x = st.selectbox("Scatter X-axis", sc_cols, index=default_x)
        sc_y = st.selectbox("Scatter Y-axis", sc_cols, index=default_y)
        fig_scatter = px.scatter(
            df_clean,
            x=sc_x,
            y=sc_y,
            color="performance_label",
            opacity=0.75,
            title=f"Scatter Plot: {sc_x} vs {sc_y}",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Row 3: Correlation Heatmap
    st.subheader("Correlation Heatmap (Numeric Features)")
    corr_matrix = df_clean[report.numeric_cols].corr().round(2)
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Pearson Correlation Matrix",
    )
    fig_corr.update_layout(height=580)
    st.plotly_chart(fig_corr, use_container_width=True)

# ===========================================================================
# TAB 3: Clustering Analysis (K-Means + PCA)
# ===========================================================================
with tab_cluster:
    st.subheader("Unsupervised Student Clustering (K-Means + PCA)")
    k_val = st.slider("Number of Clusters (k)", min_value=2, max_value=6, value=3, step=1)
    clustered_df, sil_score, elbow_df, profile_df = run_kmeans_clustering(df_clean, n_clusters=k_val)

    m1, m2 = st.columns([1, 3])
    m1.metric("Silhouette Score", f"{sil_score:.3f}", help="Closer to 1.0 indicates better-separated clusters.")
    m2.info(
        "K-Means groups students with similar academic & behavioral profiles using standardized numeric features, "
        "then projects them into 2D using Principal Component Analysis (PCA)."
    )

    cl1, cl2 = st.columns([1.4, 1])
    with cl1:
        hover_cols = [c for c in ("G3", "studytime", "failures", "absences", "performance_label") if c in clustered_df.columns]
        fig_pca = px.scatter(
            clustered_df,
            x="PCA_1",
            y="PCA_2",
            color="Cluster",
            hover_data=hover_cols,
            title=f"2D PCA Cluster Projection (k = {k_val})",
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with cl2:
        fig_elbow = px.line(
            elbow_df,
            x="k",
            y="Inertia",
            markers=True,
            title="Elbow Method (Optimal k)",
        )
        st.plotly_chart(fig_elbow, use_container_width=True)

    st.subheader("Cluster Summary Profiles")
    st.dataframe(profile_df, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 4: Model Training & Evaluation Metrics Comparison
# ===========================================================================
with tab_models:
    st.subheader("Model Training & Evaluation Metrics Comparison")
    with st.spinner("Training Logistic Regression, Decision Tree, and Random Forest..."):
        results, summary_df, feature_cols, label_encoder = train_and_evaluate_models(
            df_clean,
            include_prior_grades=include_prior_grades,
            test_size=test_size_pct / 100.0,
            lr_c=lr_c,
            dt_max_depth=dt_max_depth,
            rf_n_estimators=rf_n_estimators,
            rf_max_depth=rf_max_depth,
        )

    best_model_name = summary_df.iloc[0]["Algorithm"]
    best_f1 = summary_df.iloc[0]["F1-Score"]
    st.success(f"🏆 Best Performing Model (by F1-Score): **{best_model_name}** (F1 = **{best_f1:.3f}**)")

    # Metrics Table
    styled_summary = summary_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "5-Fold CV Accuracy"]:
        styled_summary[col] = styled_summary[col].map(lambda v: f"{v:.4f}" if pd.notna(v) else "N/A")
    st.dataframe(styled_summary, use_container_width=True, hide_index=True)

    # Grouped Bar Chart of Metrics
    melt_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "5-Fold CV Accuracy"]
    if summary_df["ROC-AUC"].notna().all():
        melt_cols.append("ROC-AUC")
    melted = summary_df.melt(id_vars="Algorithm", value_vars=melt_cols, var_name="Metric", value_name="Score")
    fig_comp = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Algorithm",
        barmode="group",
        range_y=[0, 1.08],
        text_auto=".2f",
        title="Algorithm Evaluation Metrics Comparison",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # Confusion Matrices side-by-side
    st.subheader("Confusion Matrices (Test Set)")
    cm_cols = st.columns(3)
    for col_widget, (name, res) in zip(cm_cols, results.items()):
        with col_widget:
            fig_cm = px.imshow(
                res.confusion_matrix,
                x=res.class_names,
                y=res.class_names,
                text_auto=True,
                color_continuous_scale="Blues",
                labels={"x": "Predicted", "y": "Actual"},
                title=f"{name} (Acc: {res.accuracy:.2%})",
            )
            fig_cm.update_layout(coloraxis_showscale=False, height=360)
            st.plotly_chart(fig_cm, use_container_width=True)

    # ROC Curves + Feature Importance
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        has_roc = any(r.roc_fpr is not None for r in results.values())
        if has_roc:
            fig_roc = go.Figure()
            for name, res in results.items():
                if res.roc_fpr is not None and res.roc_tpr is not None:
                    fig_roc.add_trace(
                        go.Scatter(
                            x=res.roc_fpr,
                            y=res.roc_tpr,
                            mode="lines",
                            name=f"{name} (AUC = {res.roc_auc:.3f})",
                        )
                    )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random Guess")
            )
            fig_roc.update_layout(
                title="ROC Curves (Binary Classification)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=420,
            )
            st.plotly_chart(fig_roc, use_container_width=True)
        else:
            st.info("ROC Curves are displayed in Binary (Pass / Fail) mode.")

    with r_col2:
        imp_model = st.selectbox("Inspect Top Feature Importances for:", list(results.keys()))
        top_imp = results[imp_model].feature_importance.head(12).iloc[::-1]
        fig_imp = px.bar(
            top_imp,
            x="importance",
            y="feature",
            orientation="h",
            title=f"Top 12 Influential Features — {imp_model}",
            color="importance",
            color_continuous_scale="Teal",
        )
        fig_imp.update_layout(coloraxis_showscale=False, height=420)
        st.plotly_chart(fig_imp, use_container_width=True)

# ===========================================================================
# TAB 5: Live Student Performance Predictor
# ===========================================================================
with tab_predict:
    st.subheader("🔮 Live Student Performance Predictor")
    st.caption("Adjust student attributes below to compare real-time predictions across all three trained models.")

    with st.form("student_predict_form"):
        input_data: dict[str, object] = {}
        cols_grid = st.columns(3)
        for idx, col in enumerate(feature_cols):
            target_col_ui = cols_grid[idx % 3]
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                min_v = float(df_clean[col].min())
                max_v = float(df_clean[col].max())
                med_v = float(df_clean[col].median())
                is_int = pd.api.types.is_integer_dtype(df_clean[col])
                if is_int:
                    input_data[col] = target_col_ui.number_input(
                        col, min_value=int(min_v), max_value=int(max_v), value=int(round(med_v)), step=1
                    )
                else:
                    input_data[col] = target_col_ui.number_input(
                        col, min_value=min_v, max_value=max_v, value=med_v
                    )
            else:
                options = sorted(df_clean[col].dropna().astype(str).unique().tolist())
                input_data[col] = target_col_ui.selectbox(col, options=options, index=0)

        submitted = st.form_submit_button("Predict Student Performance", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([input_data])
        pred_cols = st.columns(3)
        for ui_col, (name, res) in zip(pred_cols, results.items()):
            pred_idx = int(res.pipeline.predict(input_df)[0])
            pred_label = label_encoder.inverse_transform([pred_idx])[0]
            probs = res.pipeline.predict_proba(input_df)[0]
            conf = float(np.max(probs)) * 100
            with ui_col:
                st.metric(name, str(pred_label), f"Confidence: {conf:.1f}%")
                prob_df = pd.DataFrame({"Class": res.class_names, "Probability": probs})
                st.dataframe(prob_df, use_container_width=True, hide_index=True)
