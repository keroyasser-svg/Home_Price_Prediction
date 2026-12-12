# ------------------------------------------------------------
# House Price Prediction - Streamlit App (California Housing)
# Run:  streamlit run app.py
# ------------------------------------------------------------
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")

OUTLIER_COLS = ["AveRooms", "AveBedrms", "Population", "AveOccup"]


# ---------- 1) Load data (cached so it runs once) ----------
@st.cache_data
def load_data():
    return fetch_california_housing(as_frame=True).frame


# ---------- 2) Preprocess + train models (same steps as the notebook) ----------
@st.cache_resource
def train_all():
    df = load_data()
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # clip outliers at the 99th percentile (from the train set only)
    upper = X_train[OUTLIER_COLS].quantile(0.99)
    X_train = X_train.copy(); X_test = X_test.copy()
    X_train[OUTLIER_COLS] = X_train[OUTLIER_COLS].clip(upper=upper, axis=1)
    X_test[OUTLIER_COLS] = X_test[OUTLIER_COLS].clip(upper=upper, axis=1)

    # scaling
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "KNN (k=15)": KNeighborsRegressor(n_neighbors=15),
        "Decision Tree": DecisionTreeRegressor(max_depth=15, min_samples_leaf=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                               random_state=42, n_jobs=-1),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        rows.append({"Model": name,
                     "MAE": mean_absolute_error(y_test, pred),
                     "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                     "R2": r2_score(y_test, pred)})
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

    # clustering (K-Means, k=4) on the clipped data
    X_all = pd.concat([X_train, X_test]).sort_index()
    kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(scaler.transform(X_all))

    return models, scaler, upper, results, X.columns.tolist(), clusters


df = load_data()
with st.spinner("Training models (first run only)..."):
    models, scaler, upper, results, feature_names, clusters = train_all()

# ---------- Sidebar ----------
st.sidebar.title("🏠 House Price App")
page = st.sidebar.radio("Go to", ["Home", "Data Exploration", "Model Comparison",
                                  "Predict Price", "Clusters"])

# ---------- Page: Home ----------
if page == "Home":
    st.title("🏠 House Price Prediction")
    st.write("**Dataset:** California Housing (Scikit-learn). Each row is a census block group (an area), "
             "not a single house. The target `MedHouseVal` is in units of $100,000.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Features", len(feature_names))
    c3.metric("Best model", results.loc[0, "Model"], f"R² = {results.loc[0, 'R2']:.3f}")
    st.subheader("Sample of the data")
    st.dataframe(df.head(10))
    st.info("Use the sidebar to explore the data, compare models, predict a price, or see clusters.")

# ---------- Page: Data Exploration ----------
elif page == "Data Exploration":
    st.title("📊 Data Exploration")
    st.subheader("Descriptive statistics")
    st.dataframe(df.describe())

    col = st.selectbox("Choose a column to see its distribution", df.columns)
    fig, ax = plt.subplots()
    ax.hist(df[col], bins=50, color="steelblue")
    ax.set_xlabel(col); ax.set_ylabel("Count")
    st.pyplot(fig)

    st.subheader("Correlation with the price")
    corr = df.corr()["MedHouseVal"].drop("MedHouseVal").sort_values()
    fig, ax = plt.subplots()
    corr.plot(kind="barh", color="indianred", ax=ax)
    st.pyplot(fig)

    st.subheader("House value by location")
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(df["Longitude"], df["Latitude"], c=df["MedHouseVal"], cmap="jet", s=3, alpha=0.5)
    plt.colorbar(sc, label="MedHouseVal")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    st.pyplot(fig)

# ---------- Page: Model Comparison ----------
elif page == "Model Comparison":
    st.title("🤖 Model Comparison (test set)")
    st.dataframe(results.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.3f}"}))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    results.plot(x="Model", y="R2", kind="bar", ax=axes[0], legend=False, color="steelblue")
    axes[0].set_title("R2 (higher is better)")
    results.plot(x="Model", y="RMSE", kind="bar", ax=axes[1], legend=False, color="indianred")
    axes[1].set_title("RMSE (lower is better)")
    for a in axes:
        a.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Feature importance (Random Forest)")
    imp = pd.Series(models["Random Forest"].feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.plot(kind="barh", color="steelblue", ax=ax)
    st.pyplot(fig)

# ---------- Page: Predict Price ----------
elif page == "Predict Price":
    st.title("💰 Predict a House Price")
    model_name = st.selectbox("Choose model", list(models.keys()),
                              index=list(models.keys()).index("Random Forest"))

    c1, c2 = st.columns(2)
    with c1:
        med_inc = st.slider("MedInc (median income, $10k)", 0.5, 15.0, 3.5, 0.1)
        house_age = st.slider("HouseAge (years)", 1, 52, 29)
        ave_rooms = st.slider("AveRooms (rooms per household)", 1.0, float(upper["AveRooms"]), 5.0, 0.1)
        ave_bed = st.slider("AveBedrms (bedrooms per household)", 0.5, float(upper["AveBedrms"]), 1.0, 0.05)
    with c2:
        pop = st.slider("Population", 3, int(upper["Population"]), 1400)
        ave_occ = st.slider("AveOccup (people per household)", 1.0, float(upper["AveOccup"]), 3.0, 0.1)
        lat = st.slider("Latitude", 32.5, 42.0, 34.0, 0.01)
        lon = st.slider("Longitude", -124.4, -114.3, -118.2, 0.01)

    if st.button("Predict"):
        row = pd.DataFrame([[med_inc, house_age, ave_rooms, ave_bed, pop, ave_occ, lat, lon]],
                           columns=feature_names)
        pred = models[model_name].predict(scaler.transform(row))[0]
        st.success(f"Estimated median house value: **${pred * 100000:,.0f}**")
        st.caption("Note: this is the median value of an AREA, not the exact price of one house. "
                   "Prices are capped at about $500,000 in this dataset.")

# ---------- Page: Clusters ----------
elif page == "Clusters":
    st.title("🧩 Clusters of similar areas (K-Means, k=4)")
    data = df.copy()
    data["Cluster"] = clusters
    st.dataframe(data.groupby("Cluster").mean().round(2))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(data["Longitude"], data["Latitude"], c=data["Cluster"], cmap="tab10", s=3)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    st.pyplot(fig)
