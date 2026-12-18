
import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Mall Customer Analytics",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Mall Customer Analytics")
st.write("Customer Analysis and Segmentation using K-Means Clustering")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "mall_cus_seg.csv")


@st.cache_data
def load_data(path):
    return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")


def clean_numeric(series):
    values = series.astype(str).str.replace(
        r"[^0-9.\-]", "", regex=True
    )
    return pd.to_numeric(values, errors="coerce")


def kmeans(data, k, iterations=100):
    np.random.seed(42)

    centroids = data[
        np.random.choice(len(data), k, replace=False)
    ].copy()

    for _ in range(iterations):
        distances = np.linalg.norm(
            data[:, None] - centroids, axis=2
        )

        labels = np.argmin(distances, axis=1)
        new_centroids = centroids.copy()

        for i in range(k):
            points = data[labels == i]

            if len(points) > 0:
                new_centroids[i] = points.mean(axis=0)

        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    distances = np.linalg.norm(
        data[:, None] - centroids, axis=2
    )

    labels = np.argmin(distances, axis=1)

    return labels, centroids


if not os.path.exists(CSV_PATH):
    st.error("mall_customer.csv file not found.")
    st.stop()

try:
    df = load_data(CSV_PATH)
except Exception as e:
    st.error(f"Unable to read dataset: {e}")
    st.stop()

df.columns = df.columns.astype(str).str.strip()

if df.empty:
    st.error("Your CSV file is empty.")
    st.stop()

income_col = next(
    (c for c in df.columns if "income" in c.lower()), None
)

spending_col = next(
    (c for c in df.columns if "spending" in c.lower()), None
)

age_col = next(
    (c for c in df.columns if "age" in c.lower()), None
)

gender_col = next(
    (c for c in df.columns if "gender" in c.lower()), None
)

if income_col is None or spending_col is None:
    st.error("Income or Spending Score column not found.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

df[income_col] = clean_numeric(df[income_col])
df[spending_col] = clean_numeric(df[spending_col])

df = df.dropna(
    subset=[income_col, spending_col]
).copy()

if df.empty:
    st.error("No valid customer records found.")
    st.write("Please check your CSV column values.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

if len(df) < 2:
    st.error("At least two valid customer records are required.")
    st.stop()

if age_col:
    df[age_col] = clean_numeric(df[age_col])

if gender_col:
    df[gender_col] = df[gender_col].astype(str)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Customer Analysis",
        "Customer Segmentation",
        "Customer Details",
        "Reports"
    ]
)

st.sidebar.success(f"Loaded {len(df)} customers")

max_clusters = min(8, len(df))

k = st.sidebar.slider(
    "Number of Clusters",
    min_value=2,
    max_value=max_clusters,
    value=min(5, max_clusters)
)

features = df[
    [income_col, spending_col]
].to_numpy(dtype=float)

mean = features.mean(axis=0)
std = features.std(axis=0)
std[std == 0] = 1

scaled_data = (features - mean) / std

labels, centroids = kmeans(scaled_data, k)

df["Cluster"] = labels


if page == "Dashboard":

    st.header("Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", len(df))
    col2.metric("Total Clusters", k)
    col3.metric(
        "Average Income",
        f"{df[income_col].mean():.2f}"
    )
    col4.metric(
        "Average Spending",
        f"{df[spending_col].mean():.2f}"
    )

    st.subheader("Income Distribution")

    fig, ax = plt.subplots()
    sns.histplot(df[income_col], kde=True, ax=ax)
    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Number of Customers")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Spending Score Distribution")

    fig, ax = plt.subplots()
    sns.histplot(df[spending_col], kde=True, ax=ax)
    ax.set_xlabel("Spending Score")
    ax.set_ylabel("Number of Customers")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Customer Dataset")
    st.dataframe(df.head(10), use_container_width=True)


elif page == "Customer Analysis":

    st.header("Customer Analysis")

    if age_col and df[age_col].notna().any():

        st.subheader("Age Distribution")

        fig, ax = plt.subplots()
        sns.histplot(df[age_col].dropna(), kde=True, ax=ax)
        ax.set_xlabel("Age")
        ax.set_ylabel("Number of Customers")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Age vs Spending Score")

        fig, ax = plt.subplots()
        sns.scatterplot(
            data=df,
            x=age_col,
            y=spending_col,
            ax=ax
        )
        st.pyplot(fig)
        plt.close(fig)

    if gender_col:

        st.subheader("Gender Distribution")

        fig, ax = plt.subplots()
        sns.countplot(data=df, x=gender_col, ax=ax)
        ax.set_xlabel("Gender")
        ax.set_ylabel("Number of Customers")
        plt.xticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Income vs Spending Score")

    fig, ax = plt.subplots()
    sns.scatterplot(
        data=df,
        x=income_col,
        y=spending_col,
        ax=ax
    )
    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Spending Score")
    st.pyplot(fig)
    plt.close(fig)


elif page == "Customer Segmentation":

    st.header("Customer Segmentation")

    st.write("Customers are divided into groups using K-Means.")

    fig, ax = plt.subplots()

    sns.scatterplot(
        data=df,
        x=income_col,
        y=spending_col,
        hue="Cluster",
        palette="Set2",
        s=80,
        ax=ax
    )

    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Spending Score")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Cluster Summary")

    summary = df.groupby("Cluster").agg(
        Customer_Count=(income_col, "count"),
        Average_Income=(income_col, "mean"),
        Average_Spending=(spending_col, "mean")
    ).round(2)

    st.dataframe(summary, use_container_width=True)


elif page == "Customer Details":

    st.header("Customer Details")

    selected_cluster = st.selectbox(
        "Select Cluster",
        ["All"] + sorted(df["Cluster"].unique().tolist())
    )

    search = st.text_input("Search Customer")

    result = df.copy()

    if selected_cluster != "All":
        result = result[
            result["Cluster"] == selected_cluster
        ]

    if search:
        result = result[
            result.astype(str).apply(
                lambda row: row.str.contains(
                    search, case=False, na=False
                ).any(),
                axis=1
            )
        ]

    st.write(f"Total Customers: {len(result)}")

    st.dataframe(result, use_container_width=True)


elif page == "Reports":

    st.header("Customer Reports")

    summary = df.groupby("Cluster").agg(
        Customer_Count=(income_col, "count"),
        Average_Income=(income_col, "mean"),
        Average_Spending=(spending_col, "mean")
    ).round(2)

    st.subheader("Cluster Report")

    st.dataframe(summary, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Customer Report",
        data=csv,
        file_name="mall_customer_report.csv",
        mime="text/csv"
    )


st.divider()

st.caption(
    "Mall Customer Analytics | Python | Streamlit | K-Means Clustering"
)
