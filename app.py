import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Pasigarbo sa ADSSU | Analytics",
    page_icon="🎉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Streamlit styling ----------
st.markdown("""
<style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="stSidebar"] {background: #f1eff8;}
    .main-title {font-size: 2rem; font-weight: 750; color: #35205f; margin-bottom: 0;}
    .sub-title {color: #6d6680; font-size: 1rem; margin-top: .15rem;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e7e1f1;
        padding: 14px 16px; border-radius: 12px;
        box-shadow: 0 1px 5px rgba(40,20,80,.05);
    }
    .section-label {font-size: 1.05rem; font-weight: 700; color: #35205f;}
    .note {font-size: .85rem; color: #716a80;}
</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown('<div class="main-title">🎉 Pasigarbo sa ADSSU</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Participant Experience & Satisfaction Analytics Dashboard</div>', unsafe_allow_html=True)
st.divider()

# ---------- Sidebar ----------
st.sidebar.image("https://streamlit.io/images/brand/streamlit-mark-color.png", width=48)
st.sidebar.title("Dashboard Menu")
page = st.sidebar.radio("Navigate", ["Overview", "Satisfaction Analysis", "K-Means Clustering", "Data Preview"])
st.sidebar.divider()
st.sidebar.subheader("Dataset")
uploaded = st.sidebar.file_uploader("Upload survey file", type=["xlsx", "xls", "csv"])
st.sidebar.caption("Upload an anonymized survey export. Do not upload names, email addresses, or student numbers.")

@st.cache_data
def load_file(file, filename):
    if filename.lower().endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)

df = None
if uploaded is not None:
    try:
        df = load_file(uploaded, uploaded.name)
    except Exception as e:
        st.error(f"Could not read the uploaded file: {e}")

if df is None:
    st.info("👈 Upload your anonymized Pasigarbo participant survey Excel or CSV file using the sidebar to load your live dashboard.")
    st.subheader("Dashboard preview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Valid responses", "—")
    c2.metric("Overall satisfaction", "—")
    c3.metric("Would recommend", "—")
    c4.metric("K-Means status", "Awaiting data")
    st.warning("No dataset is connected yet. The dashboard will calculate its results from the file you upload; it does not use invented or sample results.")
    st.markdown("**How to use this app**")
    st.markdown("1. Export your Google Forms responses as Excel or CSV.\n2. Remove identifying information before uploading.\n3. Upload the file in the left sidebar.\n4. Select the satisfaction columns and filters in the analysis pages.")
    st.stop()

# ---------- Common data setup ----------
st.sidebar.success(f"Loaded {len(df):,} rows and {len(df.columns):,} columns")

# Select numeric rating columns; try converting text numeric fields where possible
numeric_cols = []
for col in df.columns:
    converted = pd.to_numeric(df[col], errors="coerce")
    if converted.notna().sum() >= max(3, int(0.5 * len(df))):
        unique = set(converted.dropna().unique())
        if len(unique) > 1 and converted.dropna().between(1,5).mean() > 0.8:
            numeric_cols.append(col)

st.sidebar.subheader("Analysis settings")
rating_cols = st.sidebar.multiselect(
    "Satisfaction rating columns (1–5)",
    options=numeric_cols,
    default=numeric_cols
)

# Basic filters for categorical columns (avoid timestamp and very high-cardinality fields)
categorical_cols = [
    c for c in df.columns
    if df[c].dtype == "object" and 1 < df[c].nunique(dropna=True) <= 20
]
filter_col = st.sidebar.selectbox("Optional category filter", ["None"] + categorical_cols)
filtered = df.copy()
if filter_col != "None":
    options = sorted(filtered[filter_col].dropna().astype(str).unique().tolist())
    chosen = st.sidebar.multiselect(f"Filter {filter_col}", options, default=options)
    filtered = filtered[filtered[filter_col].astype(str).isin(chosen)]

# Identify recommendation column heuristically
recommend_col = next((c for c in df.columns if "recommend" in c.lower()), None)
if recommend_col:
    recommend_values = filtered[recommend_col].astype(str).str.strip().str.lower()
    yes_count = recommend_values.str.startswith("yes").sum()
    recommend_pct = (yes_count / len(filtered) * 100) if len(filtered) else 0
else:
    recommend_pct = None

# Calculate rating matrix and summary
rating_data = pd.DataFrame(index=filtered.index)
for col in rating_cols:
    rating_data[col] = pd.to_numeric(filtered[col], errors="coerce")
overall_mean = rating_data.stack().mean() if not rating_data.empty else np.nan
valid_n = len(filtered)

# ---------- Pages ----------
if page == "Overview":
    st.subheader("Overview")
    a,b,c,d = st.columns(4)
    a.metric("Valid responses", f"{valid_n:,}")
    b.metric("Overall mean rating", f"{overall_mean:.2f} / 5" if pd.notna(overall_mean) else "Not available")
    c.metric("Would recommend", f"{recommend_pct:.1f}%" if recommend_pct is not None else "Column not identified")
    d.metric("Rating aspects", f"{len(rating_cols)}")
    st.divider()

    left, right = st.columns([1.5,1])
    with left:
        st.markdown('<div class="section-label">Satisfaction by aspect</div>', unsafe_allow_html=True)
        if rating_cols:
            means = rating_data.mean().sort_values(ascending=False).rename("Mean rating").reset_index()
            means.columns = ["Aspect", "Mean rating"]
            fig = px.bar(means, x="Aspect", y="Mean rating", range_y=[0,5], text_auto=".2f",
                         color="Mean rating", color_continuous_scale=["#d8c9f2","#7547bd"])
            fig.update_layout(height=420, margin=dict(l=10,r=10,t=20,b=90), xaxis_tickangle=-35,
                              coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Select numeric satisfaction rating columns in the sidebar.")
    with right:
        st.markdown('<div class="section-label">Dataset snapshot</div>', unsafe_allow_html=True)
        st.write(f"**Rows:** {len(filtered):,}")
        st.write(f"**Columns:** {len(filtered.columns):,}")
        st.write(f"**Missing cells:** {int(filtered.isna().sum().sum()):,}")
        st.write(f"**Rating fields selected:** {len(rating_cols)}")
        st.info("Use the Satisfaction Analysis page to inspect rating distributions and compare aspects.")

elif page == "Satisfaction Analysis":
    st.subheader("Satisfaction Analysis")
    if not rating_cols:
        st.warning("No rating columns selected. Choose the 1–5 rating fields in the sidebar.")
    else:
        means = rating_data.mean().sort_values(ascending=False)
        summary = pd.DataFrame({
            "Aspect": means.index,
            "Mean": means.values,
            "Valid ratings": [rating_data[c].notna().sum() for c in means.index]
        })
        st.dataframe(summary.style.format({"Mean":"{:.2f}"}), use_container_width=True, hide_index=True)
        selected = st.multiselect("Choose aspects to compare", rating_cols, default=rating_cols[:min(6,len(rating_cols))])
        if selected:
            long = filtered[selected].apply(pd.to_numeric, errors="coerce").melt(var_name="Aspect", value_name="Rating").dropna()
            fig = px.box(long, x="Aspect", y="Rating", points="all", color="Aspect")
            fig.update_layout(height=430, showlegend=False, margin=dict(l=10,r=10,t=20,b=90), xaxis_tickangle=-30)
            st.plotly_chart(fig, use_container_width=True)
        st.caption("Means and distributions are descriptive summaries of the uploaded responses. Interpret them with the sample size and sampling limitations.")

elif page == "K-Means Clustering":
    st.subheader("K-Means Clustering")
    st.write("Choose the numeric 1–5 satisfaction items to group response patterns. Clustering is performed only when the uploaded data supports it.")
    if len(rating_cols) < 2:
        st.warning("Select at least two numeric rating columns in the sidebar.")
    else:
        cluster_features = st.multiselect("Clustering features", rating_cols, default=rating_cols)
        k = st.slider("Number of clusters (k)", min_value=2, max_value=6, value=3)
        if st.button("Run K-Means", type="primary"):
            X = filtered[cluster_features].apply(pd.to_numeric, errors="coerce")
            X = X.dropna()
            if len(X) <= k:
                st.error(f"Need more than {k} complete responses. Currently available: {len(X)}.")
            elif len(X) < 30:
                st.warning(f"Only {len(X)} complete responses are available. Treat clusters as exploratory and unstable; collect more data before making conclusions.")
            else:
                scaled = StandardScaler().fit_transform(X)
                model = KMeans(n_clusters=k, random_state=42, n_init=20)
                labels = model.fit_predict(scaled)
                sil = silhouette_score(scaled, labels) if len(set(labels)) > 1 else np.nan
                result = X.copy()
                result["Cluster"] = labels.astype(str)
                p,q = st.columns(2)
                p.metric("Silhouette score", f"{sil:.3f}")
                q.metric("Responses clustered", f"{len(result):,}")
                profile = result.groupby("Cluster")[cluster_features].mean().round(2)
                st.markdown("**Cluster rating profiles (original 1–5 scale)**")
                st.dataframe(profile, use_container_width=True)
                counts = result["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Responses")
                fig = px.pie(counts, names="Cluster", values="Responses", hole=.55, title="Cluster sizes")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Cluster numbers are labels, not satisfaction rankings. Interpret each cluster from its feature averages.")
        else:
            st.info("Clustering has not been run in this session. With the current preliminary 14-response dataset, results should be treated as exploratory only.")

elif page == "Data Preview":
    st.subheader("Data Preview")
    st.caption("Check the uploaded data for column names, missing values, and data types.")
    st.dataframe(filtered.head(100), use_container_width=True)
    quality = pd.DataFrame({
        "Column": filtered.columns,
        "Data type": [str(t) for t in filtered.dtypes],
        "Missing values": [int(filtered[c].isna().sum()) for c in filtered.columns],
        "Unique values": [int(filtered[c].nunique(dropna=True)) for c in filtered.columns]
    })
    st.markdown("**Data quality summary**")
    st.dataframe(quality, use_container_width=True, hide_index=True)

st.divider()
st.caption("Pasigarbo sa ADSSU Capstone Dashboard · Prototype · Use anonymized, authorized survey data only.")
