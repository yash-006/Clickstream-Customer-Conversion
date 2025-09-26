# src/app.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# src/app.py
import streamlit as st
import pandas as pd
from src.models.predict import (
    predict_classification_from_rows,
    predict_regression_from_rows,
    predict_cluster_from_rows
)
import joblib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

st.set_page_config(page_title="Clickstream Conversion", layout="wide")
st.title("Clickstream — Customer Conversion & Revenue & Clustering")

st.markdown("Upload row-level clickstream CSV (one row per click) — the app will aggregate sessions automatically.")

uploaded_file = st.file_uploader("Upload clickstream CSV", type=["csv"])
task = st.selectbox("Choose task", ["Classification (conversion)", "Regression (revenue)", "Clustering (segments)"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Preview (first 5 rows)")
    st.dataframe(df.head())

    if st.button("Run Task"):
        try:
            if task.startswith("Classification"):
                sess = predict_classification_from_rows(df)
                st.subheader("Session-level predictions")
                st.dataframe(sess.head())
                conv_rate = sess['predicted_converted'].mean()
                st.metric("Predicted conversion rate (sessions)", f"{conv_rate:.2%}")
                st.write("Class distribution:")
                st.bar_chart(sess['predicted_converted'].value_counts())

            elif task.startswith("Regression"):
                sess = predict_regression_from_rows(df)
                st.subheader("Session-level revenue predictions")
                st.dataframe(sess.head())
                st.write("Summary of predicted revenue")
                st.write(sess['predicted_revenue'].describe())
                st.bar_chart(sess['predicted_revenue'].clip(upper=sess['predicted_revenue'].quantile(0.95)).value_counts().nlargest(20))

            else:  # Clustering
                sess = predict_cluster_from_rows(df)
                st.subheader("Session clusters")
                st.dataframe(sess.head())
                st.write("Cluster counts:")
                st.bar_chart(sess['cluster'].value_counts())

                # 2D projection using PCA for visualization
                if sess.shape[0] >= 2:
                    st.write("2D visualization of clusters (PCA projection):")
                    features = sess[['clicks','avg_price','total_price','unique_page1','month_mode','most_common_page1']]
                    pca = PCA(n_components=2)
                    proj = pca.fit_transform(features.fillna(0))
                    fig, ax = plt.subplots()
                    scatter = ax.scatter(proj[:,0], proj[:,1], c=sess['cluster'])
                    ax.set_xlabel("PC1")
                    ax.set_ylabel("PC2")
                    ax.set_title("Cluster projection (PCA)")
                    st.pyplot(fig)
        except Exception as e:
            st.error(f"Error during task execution: {e}")
            st.write("Make sure the CSV has columns: session_id, price, page1_main_category, month, country, order")

st.markdown("---")
st.caption("Note: models must be trained and saved first (run `python src/models/train.py`).")
