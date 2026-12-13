
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
import os

from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# --------------------------------------------------
# 2. CUSTOM DESIGN AND CSS
# --------------------------------------------------

st.markdown("""
<style>





.stApp {
    background: linear-gradient(135deg, #101426, #24204b, #173b50) !important;
    color: #ffffff !important;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #101426, #24204b, #173b50) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.main .block-container {
    max-width: 1500px;
    padding: 0.4rem 1rem;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #6754d9, #287b9b);
    padding: 12px 18px;
    border-radius: 12px;
    margin-bottom: 10px;
}

.hero h1 {
    color: #ffffff !important;
    font-size: 24px !important;
}

.hero p {
    color: #f0f4ff !important;
    font-size: 12px;
}

/* Headings */
h1, h2, h3 {
    color: #ffffff !important;
}

p, label, .stMarkdown {
    color: #e3e8ff;
    font-size: 12px;
}

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #202747;
    border: 1px solid #515d8a;
    border-radius: 12px;
    padding: 10px;
}

/* Metrics */
div[data-testid="stMetricLabel"] {
    color: #c4d1ff !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

/* Input labels */
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    color: #ffffff !important;
}

/* Input fields */
div[data-baseweb="input"] input {
    background: #ffffff !important;
    color: #17213b !important;
    font-size: 12px;
}

div[data-baseweb="select"] {
    color: #17213b !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #6754d9, #287b9b);
    color: #ffffff !important;
    border: none;
    border-radius: 8px;
    font-size: 12px;
}

/* Tables */
div[data-testid="stDataFrame"] {
    background: #ffffff;
}

/* Compact spacing */
div[data-testid="stVerticalBlock"] {
    gap: 0.3rem;
}

div[data-testid="stHorizontalBlock"] {
    gap: 0.5rem;
}

/* Footer */
.footer {
    text-align: center;
    color: #c4d1ff;
    padding: 8px;
    font-size: 10px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. LOAD MODEL FILES
# --------------------------------------------------

@st.cache_resource
def load_project_models():

    kmeans = joblib.load(
        os.path.join(MODEL_DIR, "kmeans_model.pkl")
    )

    scaler = joblib.load(
        os.path.join(MODEL_DIR, "scaler.pkl")
    )

    with open(
        os.path.join(MODEL_DIR, "cluster_labels.pkl"), "rb"
    ) as file:
        cluster_labels = pickle.load(file)

    item_matrix = load_npz(
        os.path.join(MODEL_DIR, "product_item_matrix.npz")
    )

    with open(
        os.path.join(MODEL_DIR, "product_names.pkl"), "rb"
    ) as file:
        product_names = pickle.load(file)

    return kmeans, scaler, cluster_labels, item_matrix, product_names


required_files = [
    "kmeans_model.pkl",
    "scaler.pkl",
    "cluster_labels.pkl",
    "product_item_matrix.npz",
    "product_names.pkl"
]

missing_files = [
    f for f in required_files
    if not os.path.exists(os.path.join(MODEL_DIR, f))
]

if missing_files:
    st.error("Required model files are missing:")
    st.write(missing_files)
    st.stop()

try:
    kmeans, scaler, cluster_labels, item_matrix, product_names = (
        load_project_models()
    )
except Exception as e:
    st.error("Unable to load the project models.")
    st.exception(e)
    st.stop()

product_indices = {
    product: index
    for index, product in enumerate(product_names)
}

# --------------------------------------------------
# 4. HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🛍️ Shopper Spectrum</h1>
    <p>
        Customer Segmentation & Product Recommendation
        <br>
        Transforming Retail Transactions into Business Insights
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 5. DASHBOARD INFORMATION
# --------------------------------------------------

st.markdown("""
<div class="section-heading">
    📊 Project Dashboard
</div>
""", unsafe_allow_html=True)

info1, info2, info3 = st.columns(3)

with info1:
    st.metric("Recommendation Products", len(product_names))

with info2:
    st.metric("Customer Segments", kmeans.n_clusters)

with info3:
    st.metric("Recommendation Method", "Item-Based CF")

st.write("")


# --------------------------------------------------
# 6. MAIN DASHBOARD
# --------------------------------------------------

left, right = st.columns([2, 1], gap="small")

# --------------------------------------------------
# LEFT SIDE
# --------------------------------------------------

with left:

    # CUSTOMER SEGMENTATION

    with st.container(border=True):

        st.subheader("👥 Customer Segmentation")

        st.write(
            "Enter customer RFM values to identify "
            "the customer's purchasing behaviour."
        )

        with st.form("customer_form_main"):

            recency = st.number_input(
                "Recency (Days)",
                min_value=0,
                value=30,
                step=1
            )

            frequency = st.number_input(
                "Frequency (Invoices)",
                min_value=1,
                value=5,
                step=1
            )

            monetary = st.number_input(
                "Monetary (Total Spending)",
                min_value=0.0,
                value=1000.0,
                step=100.0
            )

            predict_button = st.form_submit_button(
                "Predict Customer Segment"
            )

        if predict_button:

            input_data = pd.DataFrame({
                "Recency": [recency],
                "Frequency": [frequency],
                "Monetary": [monetary]
            })

            input_log = np.log1p(input_data)
            input_scaled = scaler.transform(input_log)

            predicted_cluster = int(
                kmeans.predict(input_scaled)[0]
            )

            if isinstance(cluster_labels, dict):
                predicted_segment = cluster_labels.get(
                    predicted_cluster,
                    cluster_labels.get(
                        str(predicted_cluster),
                        f"Cluster {predicted_cluster}"
                    )
                )
            else:
                predicted_segment = cluster_labels[predicted_cluster]

            st.success(
                f"Predicted Segment: {predicted_segment}"
            )

            st.dataframe(
                pd.DataFrame({
                    "Metric": ["Recency", "Frequency", "Monetary"],
                    "Value": [recency, frequency, monetary]
                }),
                use_container_width=True,
                hide_index=True
            )

    # PRODUCT RECOMMENDATIONS

    with st.container(border=True):

        st.subheader("🛒 Product Recommendations")

        st.write(
            "Select a product to discover five similar products."
        )

        selected_product = st.selectbox(
            "Select a Product",
            product_names
        )

        recommend_button = st.button(
            "✨ Recommend Similar Products"
        )

        if recommend_button:

            product_index = product_indices[selected_product]

            similarity_scores = cosine_similarity(
                item_matrix[product_index],
                item_matrix
            ).flatten()

            similarity_scores[product_index] = -1

            top_indices = np.argsort(
                similarity_scores
            )[::-1][:5]

            recommendations = pd.DataFrame({
                "Recommended Product": [
                    product_names[i] for i in top_indices
                ],
                "Similarity Score": [
                    round(float(similarity_scores[i]), 4)
                    for i in top_indices
                ]
            })

            st.success("Top 5 Similar Products")

            st.dataframe(
                recommendations,
                use_container_width=True,
                hide_index=True
            )


# --------------------------------------------------
# RIGHT SIDE - METHODS
# --------------------------------------------------

with right:

    with st.container(border=True):

        st.subheader("⚙️ Project Methods")

        methods = [
            "01. Data Preprocessing",
            "02. Exploratory Data Analysis",
            "03. RFM Analysis",
            "04. Data Standardization",
            "05. K-Means Clustering",
            "06. Customer Segmentation",
            "07. Collaborative Filtering",
            "08. Cosine Similarity",
            "09. Top 5 Recommendations"
        ]

        for method in methods:
            st.write(method)

        st.divider()

        st.subheader("📌 Customer Segments")

        st.write("🟢 High-Value Customers")
        st.write("🔵 Regular Customers")
        st.write("🟡 Occasional Customers")
        st.write("🔴 At-Risk Customers")

        st.divider()

        st.subheader("🧰 Technologies")

        st.write("Python • Pandas • NumPy")
        st.write("Scikit-learn • SciPy")
        st.write("Streamlit • Machine Learning")


# --------------------------------------------------
# 7. FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    Shopper Spectrum | E-Commerce and Retail Analytics
    <br>
    Customer Intelligence • Machine Learning • Recommendations
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    Shopper Spectrum | E-Commerce and Retail Analytics
    <br>
    Customer Intelligence • Machine Learning • Recommendations
</div>
""", unsafe_allow_html=True)
