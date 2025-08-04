import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

# Load preprocessed data (you should save/load this properly in real app)
@st.cache_data
def load_data():
    df = pd.read_csv("data/online_retail.csv", encoding='ISO-8859-1')
    df.dropna(subset=['CustomerID'], inplace=True)
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    df.drop_duplicates(inplace=True)
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    return df

df = load_data()

# RFM clustering setup
snapshot = pd.to_datetime(df['InvoiceDate']).max() + pd.Timedelta(days=1)
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot - pd.to_datetime(x).max()).days,
    'InvoiceNo': 'nunique',
    'TotalAmount': 'sum'
}).reset_index()
rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])
kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Product similarity setup
pivot = df.pivot_table(index='CustomerID', columns='StockCode', values='Quantity', aggfunc='sum').fillna(0)
similarity_df = pd.DataFrame(cosine_similarity(pivot.T), index=pivot.columns, columns=pivot.columns)
product_map = df[['StockCode', 'Description']].drop_duplicates().set_index('StockCode')

# App Layout
st.title("🛒 Shopper Spectrum")

tab1, tab2 = st.tabs(["🎯 Product Recommendation", "📊 Customer Segmentation"])

# ----------- TAB 1: PRODUCT RECOMMENDER ----------------
with tab1:
    st.header("Get Similar Products")
    product_code = st.text_input("Enter Product Code (e.g., 85123A)")

    if st.button("Get Recommendations"):
        if product_code not in similarity_df.columns:
            st.error("❌ Product not found.")
        else:
            similar = similarity_df[product_code].sort_values(ascending=False).iloc[1:6]
            st.success("Top 5 Similar Products:")
            for code in similar.index:
                name = product_map.loc[code].values[0] if code in product_map.index else "Unknown"
                st.markdown(f"**{code}**: {name}")

# ----------- TAB 2: CUSTOMER SEGMENT PREDICTOR ----------------
with tab2:
    st.header("Customer Segment Predictor")

    r = st.number_input("Recency (days)", min_value=0, step=1)
    f = st.number_input("Frequency (orders)", min_value=1, step=1)
    m = st.number_input("Monetary (spend)", min_value=1.0, step=1.0)

    if st.button("Predict Cluster"):
        user_scaled = scaler.transform([[r, f, m]])
        cluster = kmeans.predict(user_scaled)[0]

        # Interpret cluster
        cluster_map = {
            0: "🔴 At-Risk",
            1: "🟢 High-Value",
            2: "🟡 Regular",
            3: "🔵 Occasional"
        }
        label = cluster_map.get(cluster, f"Cluster {cluster}")
        st.success(f"Predicted Segment: **{label}**")