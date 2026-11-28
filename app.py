from pathlib import Path
import json
import base64
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")


# Custom Professional Dashboard UI

st.markdown("""
<style>
.stApp {
    background-color: #f3f6fb;
    color: #24364b;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}

/* Headings */
h1, h2, h3, h4 {
    color: #15385b !important;
}
/* Hero Header Text Visibility */
.stMarkdown .hero-header h1 {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

.stMarkdown .hero-header p {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
/* Paragraphs and captions */
.stMarkdown p,
.stCaption,
[data-testid="stCaptionContainer"] {
    color: #34495e !important;
}

/* Input labels */
.stNumberInput label,
.stSelectbox label {
    color: #183b60 !important;
    font-weight: 600 !important;
}

/* Input boxes */
.stNumberInput input {
    background-color: white !important;
    color: #172b42 !important;
    border: 1px solid #b8c9dc !important;
}

/* Number Input Controls */
div[data-testid="stNumberInput"] button {
    background-color: #45413d !important;
    color: white !important;
    border: none !important;
    box-shadow: none !important;
}

/* Divider between minus and plus */
div[data-testid="stNumberInput"] button:last-of-type {
    border-left: 1px solid #888078 !important;
}

/* Button symbols */
div[data-testid="stNumberInput"] button svg {
    color: white !important;
    fill: white !important;
}

div[data-testid="stNumberInput"] button:hover {
    background-color: #57514b !important;

}

/* Regression Algorithm Dropdown */
div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid #b8c9dc !important;
    border-radius: 8px !important;
}

/* Selected algorithm text */
div[data-testid="stSelectbox"] [role="combobox"] {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* Dark arrow section */
div[data-testid="stSelectbox"] [data-baseweb="select"] > div > div:last-child {
    background-color: #45413d !important;
    border-radius: 0 7px 7px 0 !important;
}

/* White dropdown arrow */
div[data-testid="stSelectbox"] [data-baseweb="select"] svg {
    color: #ffffff !important;
    fill: #ffffff !important;
    stroke: #ffffff !important;
}

/* Dropdown options */
div[data-baseweb="popover"],
div[data-baseweb="popover"] ul,
div[role="listbox"] {
    background-color: #ffffff !important;
}

div[role="option"] {
    background-color: #ffffff !important;
    color: #15385b !important;
}

div[role="option"]:hover {
    background-color: #e8f0f8 !important;
}
 

/* Dropdown menu */
div[data-baseweb="popover"] ul {
    background-color: #ffffff !important;
}

div[data-baseweb="popover"] li {
    background-color: #ffffff !important;
    color: #15385b !important;
}

div[data-baseweb="popover"] li:hover {
    background-color: #e8f0f8 !important;
}
/* Force Dropdown Box to White */
div[data-testid="stSelectbox"] [role="combobox"] {
    background-color: #ffffff !important;
    background: #ffffff !important;
    border: 1px solid #b8c9dc !important;
    border-radius: 8px !important;
}

/* Selected Algorithm Text */
div[data-testid="stSelectbox"] [role="combobox"] span {
    color: #15385b !important;
    -webkit-text-fill-color: #15385b !important;
}

/* Dropdown Options */
div[data-baseweb="popover"],
div[data-baseweb="popover"] ul,
div[role="listbox"] {
    background-color: #ffffff !important;
}

div[role="option"] {
    background-color: #ffffff !important;
    color: #15385b !important;
}

div[role="option"]:hover {
    background-color: #e8f0f8 !important;
    color: #15385b !important;
}

/* Force all navigation tab text to dark blue */
.stTabs [role="tab"],
.stTabs [role="tab"] *,
.stTabs [data-baseweb="tab"] *,
.stTabs [data-testid="stMarkdownContainer"] p {
    color: #15385b !important;
    -webkit-text-fill-color: #15385b !important;
}
/* Make the two information messages white */
div[data-testid="stAlert"] p {
    color: white !important;
    -webkit-text-fill-color: white !important;
}
/* Metric cards */
[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #d5e1ee;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #15385b !important;
}

/* Predict House Price Button */
.stButton > button,
.stButton > button *,
.stButton button[kind="primary"],
.stButton button[kind="primary"] * {
    background-color: #21649a !important;
    color: white !important;
    -webkit-text-fill-color: white !important;
    border: none !important;
    border-radius: 8px;
    font-weight: bold !important;
}

.stButton > button:hover,
.stButton > button:hover * {
    background-color: #174b75 !important;
    color: white !important;
    -webkit-text-fill-color: white !important;
}
/* Prediction Result Card */
.prediction-card {
    background: linear-gradient(120deg, #15385b, #21649a);
    padding: 25px;
    border-radius: 14px;
    text-align: center;
    margin-top: 18px;
    box-shadow: 0 5px 15px rgba(21, 56, 91, 0.15);
}

.prediction-card h3 {
    color: #e4edf7 !important;
    font-size: 18px;
    margin-bottom: 12px;
}

.prediction-card .price {
    color: white !important;
    font-size: 34px;
    font-weight: bold;
}

.prediction-card .algorithm {
    color: #e4edf7 !important;
    font-size: 14px;
    margin-top: 10px;
}
/* Footer */
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# Professional Hero Header with House Background

house_bg_path = ROOT / "house_bg.jpg"

with open(house_bg_path, "rb") as image_file:
    house_bg = base64.b64encode(image_file.read()).decode()

st.html(f"""
<div class="hero-header" style="
    background-image:
        linear-gradient(rgba(15, 45, 80, 0.65), rgba(15, 45, 80, 0.65)),
        url('data:image/jpeg;base64,{house_bg}');
    background-size: cover;
    background-position: center;
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 22px;
    color: white;
    box-shadow: 0 5px 15px rgba(21, 56, 91, 0.15);
">
    <div style="font-size: 42px; margin-bottom: 8px;">🏠</div>

    <h1 style="color: white !important; font-size: 34px; margin: 0;">
        House Price Prediction
    </h1>

    <p style="color: #e4edf7 !important; font-size: 17px;
       margin-top: 8px; margin-bottom: 12px;">
        Powered by Machine Learning Regression Algorithms
    </p>

    <p style="color: #ffffff !important; font-size: 14px; margin: 0;">
        Predict house values • Compare algorithms • Explore model performance
    </p>
</div>
""")
# Dashboard Summary Cards
st.markdown("""
<style>
.summary-card {
    background: white;
    border: 1px solid #d5e1ee;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 3px 10px rgba(21, 56, 91, 0.06);
}
.summary-card h3 {
    color: #15385b !important;
    font-size: 15px;
    margin-bottom: 10px;
}
.summary-card p {
    color: #21649a !important;
    font-size: 25px;
    font-weight: bold;
    margin: 0;
}
</style>
""", unsafe_allow_html=True)
@st.cache_resource
def load_resources():
    housing = fetch_california_housing(as_frame=True)
    X, y = housing.data, housing.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    names = {
        "Linear Regression": "linear_regression.joblib",
        "Ridge Regression": "ridge_regression.joblib",
        "Decision Tree": "decision_tree.joblib",
        "Random Forest": "random_forest.joblib",
    }
    loaded = {}
    for label, filename in names.items():
        path = MODEL_DIR / filename
        if path.exists():
            loaded[label] = joblib.load(path)
    return housing, X_test, y_test, loaded

try:
    housing, X_test, y_test, models = load_resources()
except Exception as exc:
    st.error("Could not load the California Housing dataset. Check your internet connection and try again.")
    st.exception(exc)
    st.stop()

if not models:
    st.warning("The trained model files are missing. Run `python train_model.py` first, then restart the app.")
    st.stop()
# Dashboard Summary Cards
metrics_path = MODEL_DIR / "model_metrics.csv"

if metrics_path.exists():
    summary_metrics = pd.read_csv(metrics_path).sort_values(
        "R2 Score", ascending=False
    )
    best_model_name = summary_metrics.iloc[0]["Model"]
else:
    best_model_name = "Not Available"

st.markdown("<br>", unsafe_allow_html=True)

card1, card2, card3 = st.columns(3)

with card1:
    st.markdown(f"""
    <div class="summary-card">
        <h3>📊 Dataset Records</h3>
        <p>{len(housing.data):,}</p>
    </div>
    """, unsafe_allow_html=True)

with card2:
    st.markdown(f"""
    <div class="summary-card">
        <h3>🤖 ML Algorithms</h3>
        <p>{len(models)}</p>
    </div>
    """, unsafe_allow_html=True)

with card3:
    st.markdown(f"""
    <div class="summary-card">
        <h3>🏆 Best Model</h3>
        <p style="font-size: 19px;">{best_model_name}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
tab_predict, tab_compare, tab_about = st.tabs(
    ["🔮 Predict Price", "📊 Model Comparison", "ℹ️ About Project"]
)


with tab_predict:
    st.subheader("🏡 Enter House Details")
    st.write("Enter the housing details below and select a regression algorithm to estimate the house value.")

    st.markdown(
    '<p style="color: white;">Fill in all 8 features to generate a prediction.</p>',
    unsafe_allow_html=True
)

    c1, c2, c3 = st.columns(3)

    with c1:
        MedInc = st.number_input(
            "Median Income", 0.5, 15.0, 5.0, 0.1,
        )
        HouseAge = st.number_input("Median House Age (years)", 1.0, 52.0, 20.0, 1.0)
        AveRooms = st.number_input("Average Rooms", 1.0, 20.0, 5.0, 0.1)

    with c2:
        AveBedrms = st.number_input("Average Bedrooms", 0.5, 5.0, 1.0, 0.1)
        Population = st.number_input("Population", 3.0, 40000.0, 1000.0, 10.0)
        AveOccup = st.number_input("Average Household Occupancy", 0.5, 20.0, 3.0, 0.1)

    with c3:
        Latitude = st.number_input("Latitude", 32.0, 42.0, 34.0, 0.01)
        Longitude = st.number_input("Longitude", -125.0, -114.0, -119.0, 0.01)
        algorithm = st.selectbox("Select Regression Algorithm", list(models.keys()))

    st.divider()

    if st.button("🔮 Predict House Price", type="primary", use_container_width=True):
        row = pd.DataFrame([{
            "MedInc": MedInc,
            "HouseAge": HouseAge,
            "AveRooms": AveRooms,
            "AveBedrms": AveBedrms,
            "Population": Population,
            "AveOccup": AveOccup,
            "Latitude": Latitude,
            "Longitude": Longitude
        }])

        prediction = float(models[algorithm].predict(row)[0])
        usd = prediction * 100000

        st.markdown(
            '<p style="color: #15385b; font-weight: bold;">Prediction Generated Successfully!</p>',    unsafe_allow_html=True
)


          # Display prediction result
        st.markdown(f"""
                <div class="prediction-card">
                    <h3>🏡 Estimated Median House Value</h3>
                    <div class="price">${usd:,.0f} USD</div>
                    <div class="algorithm">
                        Regression Algorithm: {algorithm}
                    </div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown(
            '<p style="color: #15385b; font-weight: 600;">This is an educational estimate based on historical California Housing data, not a live property valuation.</p>',
            unsafe_allow_html=True
        )

with tab_compare:
    st.subheader("Model Performance Overview")

    metrics_path = MODEL_DIR / "model_metrics.csv"

    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path).sort_values(
            "R2 Score", ascending=False
        )

        # Display performance cards
        cols = st.columns(4)

        for col, (_, model) in zip(cols, metrics.iterrows()):
            with col:
                st.metric(
                    label=f"{model['Model']} R²",
                    value=f"{model['R2 Score']:.4f}"
                )

        best_model = metrics.iloc[0]

        st.markdown(
            f"<p style='color: #15385b; font-weight: bold; font-size: 18px;'>"
            f"Best Performing Model: {best_model['Model']} "
            f"(R² Score: {best_model['R2 Score']:.4f})"
            f"</p>",
            unsafe_allow_html=True
        )

        # Model Performance Insights
        lowest_mae_model = metrics.loc[metrics["MAE"].idxmin()]

        st.markdown("### 🏆 Performance Insights")

        insight1, insight2, insight3 = st.columns(3)

        with insight1:
            st.metric(
                label="🏆 Best Performing Model",
                value=best_model["Model"]
            )

        with insight2:
            st.metric(
                label="📈 Highest R² Score",
                value=f"{best_model['R2 Score']:.4f}"
            )

        with insight3:
            st.metric(
                label="🎯 Lowest MAE",
                value=f"{lowest_mae_model['MAE']:.4f}",
                help=f"Achieved by {lowest_mae_model['Model']}"
            )

        st.caption(
            f"Highest R²: {best_model['Model']} | "
            f"Lowest MAE: {lowest_mae_model['Model']}"
        )

        st.divider()

        st.subheader("Detailed Model Comparison")

        st.table(
            metrics.style
            .format({
                "R2 Score": "{:.4f}",
                "MAE": "{:.4f}",
                "RMSE": "{:.4f}"
            })
            .hide(axis="index")
            .set_properties(**{
                "background-color": "#ffffff",
                "color": "#15385b",
                "border": "1px solid #d5e1ee"
            })
            .set_table_styles([
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#ffffff"),
                        ("color", "#15385b"),
                        ("font-weight", "bold"),
                        ("border", "1px solid #d5e1ee")
                    ]
                },
                {
                    "selector": "td",
                    "props": [
                        ("background-color", "#ffffff"),
                        ("color", "#15385b"),
                        ("border", "1px solid #d5e1ee")
                    ]
                }
            ])
        )

        st.caption(
            "Higher R² is better. Lower MAE and RMSE are better. "
            "Errors are measured in $100,000 target units."
        )

        fig, ax = plt.subplots(figsize=(4, 3))

        ax.bar(metrics["Model"], metrics["R2 Score"], width=0.5)

        ax.set_ylabel("R² Score")
        ax.set_title("R² Score by Regression Algorithm")
        ax.tick_params(axis="x", labelsize=7, rotation=15)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

    else:
        st.warning("Metrics file not found. Run train_model.py first.")


with tab_about:
    st.subheader("Project overview")
    st.markdown("""
    **Objective:** Predict median house value using supervised regression.

    **Dataset:** California Housing dataset distributed through scikit-learn.

    **Input features:**
    - Median income
    - Median house age
    - Average rooms and bedrooms
    - Population and average occupancy
    - Latitude and longitude

    **Algorithms compared:**
    1. Linear Regression
    2. Ridge Regression
    3. Decision Tree Regression
    4. Random Forest Regression

    **Evaluation metrics:** R² score, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE).

    **Limitations:** Dataset values reflect the historical California dataset and are not current local property quotes. Predictions are approximate.
    """)
    st.write("Dataset rows:", f"{len(housing.data):,}")
   
    st.write("Dataset feature names:", ", ".join(housing.feature_names))

st.divider()
st.caption("Developed as an educational Machine Learning project.")
