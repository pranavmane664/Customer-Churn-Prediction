
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import sqlite3
from pathlib import Path

# =========================================================
# 1. PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATHS = [
    BASE_DIR / "data" / "customer_churn.csv",
    BASE_DIR / "customer_churn.csv"
]

MODEL_PATHS = [
    BASE_DIR / "models" / "churn_model.pkl",
    BASE_DIR / "churn_model.pkl"
]

# =========================================================
# 2. PREMIUM MIDNIGHT BLUE + CYAN THEME
# =========================================================
st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(circle at top right, #172E4C 0%, #0B1424 48%);
    color: #EAF2FF;
}

[data-testid="stHeader"] {
    background: rgba(11, 20, 36, 0.95);
}

[data-testid="stSidebar"] {
    background: #111F35;
    border-right: 1px solid #294766;
}

[data-testid="stSidebar"] * {
    color: #EAF2FF !important;
}

h1, h2, h3, h4 {
    color: #43D9E8 !important;
    font-weight: 700 !important;
}

p, label, li, .stMarkdown {
    color: #DCE8F5;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1B3150, #14263E);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #315879;
    box-shadow: 0 5px 18px rgba(0,0,0,0.18);
}

[data-testid="stMetricLabel"] {
    color: #B9CBE0 !important;
    font-size: 14px !important;
}

[data-testid="stMetricValue"] {
    color: #43D9E8 !important;
    font-weight: 800 !important;
}

[data-testid="stMetricDelta"] {
    color: #55D6A5 !important;
}

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #087F8C, #13B8B1);
    color: #FFFFFF !important;
    border: 1px solid #35D4D0;
    border-radius: 9px;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: #0C9CA5;
    color: #FFFFFF !important;
    border: 1px solid #7BF3EC;
}

input, textarea {
    color: #FFFFFF !important;
}

[data-baseweb="select"] > div {
    background: #1B3150 !important;
    color: #FFFFFF !important;
    border-color: #426583 !important;
}

[data-testid="stFileUploader"] {
    background: #172A43;
    border: 1px dashed #43D9E8;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #315879;
    border-radius: 10px;
}

.stAlert {
    background: #172A43;
    color: #FFFFFF;
    border-radius: 10px;
}

hr {
    border-color: #315879;
}

div[data-testid="stForm"] {
    background: #14263E;
    border: 1px solid #315879;
    padding: 22px;
    border-radius: 14px;
}

.small-note {
    color: #AFC3D9;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD DATASET
# =========================================================
@st.cache_data
def load_dataset(path):
    data = pd.read_csv(path)
    data.columns = [
        str(c).replace("\ufeff", "").strip()
        for c in data.columns
    ]

    if "Churn" not in data.columns:
        raise ValueError("Dataset must contain Churn column.")

    data["Churn"] = (
        data["Churn"].astype(str).str.strip().str.title()
    )

    for col in ["Tenure", "MonthlyCharges", "TotalCharges",
                "SeniorCitizen"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in [
        "Gender", "Contract", "InternetService", "PaymentMethod"
    ]:
        if col in data.columns:
            data[col] = data[col].astype("string").str.strip()

    return data


data_path = next(
    (p for p in DATA_PATHS if p.exists()),
    None
)

if data_path is None:
    st.error(
        "Dataset not found. Add customer_churn.csv in the root "
        "folder or inside the data folder."
    )
    st.stop()

try:
    df = load_dataset(data_path)
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

required_columns = [
    "Churn", "MonthlyCharges", "Tenure",
    "Contract", "InternetService", "PaymentMethod"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

df = df.dropna(subset=["Churn"]).copy()

if df.empty:
    st.error("Dataset has no valid customer records.")
    st.stop()


# =========================================================
# 4. LOAD TRAINED MODEL
# =========================================================
@st.cache_resource
def load_model(path):
    saved = joblib.load(path)

    if isinstance(saved, dict) and "model" in saved:
        model = saved["model"]
        model_name = saved.get("model_name", type(model).__name__)
        features = saved.get("features", [])
    else:
        model = saved
        model_name = type(model).__name__
        features = []

    return model, model_name, features


model_path = next(
    (p for p in MODEL_PATHS if p.exists()),
    None
)

model = None
model_name = "Not available"
model_features = []
model_error = None

if model_path is not None:
    try:
        model, model_name, model_features = load_model(model_path)
    except Exception as e:
        model_error = str(e)
else:
    model_error = "Model file not found in models/ or project root."


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================
def churn_flag(series):
    return (
        series.astype(str).str.strip().str.lower()
        .isin(["yes", "1", "true"])
    )


def style_chart(fig):
    fig.update_layout(
        paper_bgcolor="#172A43",
        plot_bgcolor="#172A43",
        font=dict(color="#EAF2FF"),
        title_font=dict(color="#43D9E8", size=17),
        legend_title_font=dict(color="#EAF2FF"),
        margin=dict(l=25, r=25, t=60, b=25)
    )
    fig.update_xaxes(
        gridcolor="#294766",
        zerolinecolor="#294766"
    )
    fig.update_yaxes(
        gridcolor="#294766",
        zerolinecolor="#294766"
    )
    st.plotly_chart(fig, use_container_width=True)


def churn_rate_by(column, frame):
    result = (
        frame.groupby(column, dropna=False)["Churn"]
        .apply(lambda x: churn_flag(x).mean() * 100)
        .reset_index(name="Churn Rate")
        .sort_values("Churn Rate", ascending=False)
    )
    return result


# =========================================================
# 6. HEADER
# =========================================================
st.title("📊 CUSTOMER CHURN INTELLIGENCE")

st.markdown(
    "#### Machine Learning • Customer Analytics • Retention Strategy"
)

st.caption(
    "An interactive business intelligence dashboard "
    "to understand customer retention and churn behaviour."
)

st.markdown("---")


# =========================================================
# 7. SIDEBAR NAVIGATION
# =========================================================
st.sidebar.title("🚀 CHURN ANALYTICS")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Churn Analysis",
        "Customer Prediction",
        "SQL Insights",
        "Dataset Explorer",
        "Model Information"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Project Details")
st.sidebar.write("**Technology:** Python, SQL, ML")
st.sidebar.write("**Dashboard:** Streamlit")
st.sidebar.write("**Model:**", model_name)

if model_error:
    st.sidebar.warning("Model not loaded")

st.sidebar.markdown("---")
st.sidebar.caption("Customer Churn Prediction Project")


# =========================================================
# 8. FILTERS
# =========================================================
st.sidebar.subheader("🔎 Data Filters")

filtered_df = df.copy()

if "Contract" in df.columns:
    contract_options = sorted(
        df["Contract"].dropna().astype(str).unique().tolist()
    )
    selected_contracts = st.sidebar.multiselect(
        "Contract Type",
        contract_options,
        default=contract_options
    )
    filtered_df = filtered_df[
        filtered_df["Contract"].astype(str).isin(selected_contracts)
    ]

if "InternetService" in df.columns:
    internet_options = sorted(
        df["InternetService"].dropna().astype(str).unique().tolist()
    )
    selected_internet = st.sidebar.multiselect(
        "Internet Service",
        internet_options,
        default=internet_options
    )
    filtered_df = filtered_df[
        filtered_df["InternetService"].astype(str).isin(selected_internet)
    ]

if "PaymentMethod" in df.columns:
    payment_options = sorted(
        df["PaymentMethod"].dropna().astype(str).unique().tolist()
    )
    selected_payment = st.sidebar.multiselect(
        "Payment Method",
        payment_options,
        default=payment_options
    )
    filtered_df = filtered_df[
        filtered_df["PaymentMethod"].astype(str).isin(selected_payment)
    ]

if filtered_df.empty:
    st.warning("No customers match the selected filters.")
    st.stop()


# =========================================================
# 9. COMMON KPIs
# =========================================================
total_customers = len(filtered_df)
churned_customers = int(churn_flag(filtered_df["Churn"]).sum())
retained_customers = total_customers - churned_customers

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers else 0
)

avg_monthly = filtered_df["MonthlyCharges"].mean()
total_monthly = filtered_df["MonthlyCharges"].sum()

avg_tenure = (
    filtered_df["Tenure"].mean()
    if "Tenure" in filtered_df.columns else 0
)


# =========================================================
# 10. EXECUTIVE OVERVIEW
# =========================================================
if page == "Executive Overview":

    st.header("📌 Executive Overview")
    st.caption("High-level customer and business performance.")

    a, b, c, d = st.columns(4)

    a.metric("Total Customers", f"{total_customers:,}")
    b.metric("Churned Customers", f"{churned_customers:,}")
    c.metric("Retained Customers", f"{retained_customers:,}")
    d.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.markdown("---")

    a, b, c = st.columns(3)

    a.metric("Total Monthly Charges", f"₹{total_monthly:,.2f}")
    b.metric("Average Monthly Charges", f"₹{avg_monthly:,.2f}")
    c.metric("Average Tenure", f"{avg_tenure:.1f} months")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Churn Distribution")

        counts = (
            filtered_df["Churn"]
            .value_counts()
            .rename_axis("Customer Status")
            .reset_index(name="Customers")
        )

        fig = px.pie(
            counts,
            names="Customer Status",
            values="Customers",
            hole=0.55,
            title="Churn vs Retained Customers"
        )
        style_chart(fig)

    with right:
        st.subheader("Customer Churn by Contract")

        contract_counts = (
            filtered_df.groupby(["Contract", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            contract_counts,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group",
            title="Contract-wise Customer Status"
        )
        style_chart(fig)

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Average Monthly Charges by Churn")

        charge_data = (
            filtered_df.groupby("Churn", as_index=False)
            ["MonthlyCharges"].mean()
        )

        fig = px.bar(
            charge_data,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            title="Average Monthly Charges"
        )
        style_chart(fig)

    with right:
        st.subheader("Customer Tenure Distribution")

        fig = px.histogram(
            filtered_df.dropna(subset=["Tenure"]),
            x="Tenure",
            color="Churn",
            nbins=25,
            title="Tenure in Months"
        )
        style_chart(fig)

    st.markdown("---")
    st.subheader("Recent Customer Records")
    st.dataframe(
        filtered_df.head(20),
        use_container_width=True
    )


# =========================================================
# 11. CHURN ANALYSIS
# =========================================================
elif page == "Churn Analysis":

    st.header("📈 Deep Customer Churn Analysis")

    chart_columns = [
        ("Contract", "Churn by Contract"),
        ("InternetService", "Churn by Internet Service"),
        ("PaymentMethod", "Churn by Payment Method"),
        ("Gender", "Churn by Gender")
    ]

    available = [
        (col, title)
        for col, title in chart_columns
        if col in filtered_df.columns
    ]

    for i in range(0, len(available), 2):
        cols = st.columns(2)

        for j, (column, title) in enumerate(available[i:i+2]):
            with cols[j]:
                st.subheader(title)

                result = churn_rate_by(column, filtered_df)

                fig = px.bar(
                    result,
                    x=column,
                    y="Churn Rate",
                    color="Churn Rate",
                    title=title,
                    labels={"Churn Rate": "Churn Rate (%)"}
                )

                fig.update_yaxes(range=[0, 100])
                style_chart(fig)

                st.dataframe(
                    result.round(2),
                    use_container_width=True
                )

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Tenure by Customer Status")

        fig = px.box(
            filtered_df.dropna(subset=["Tenure"]),
            x="Churn",
            y="Tenure",
            color="Churn",
            title="Tenure Comparison"
        )
        style_chart(fig)

    with right:
        st.subheader("Monthly Charges by Customer Status")

        fig = px.box(
            filtered_df.dropna(subset=["MonthlyCharges"]),
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly Charges Comparison"
        )
        style_chart(fig)

    st.markdown("---")
    st.header("💡 Business Insights & Recommendations")

    if "Contract" in filtered_df.columns:
        contract_result = churn_rate_by("Contract", filtered_df)
        if not contract_result.empty:
            highest = contract_result.iloc[0]
            st.info(
                f"Highest churn contract category: "
                f"{highest['Contract']} "
                f"({highest['Churn Rate']:.2f}% churn rate)."
            )

    if "PaymentMethod" in filtered_df.columns:
        payment_result = churn_rate_by("PaymentMethod", filtered_df)
        if not payment_result.empty:
            highest = payment_result.iloc[0]
            st.info(
                f"Highest churn payment category: "
                f"{highest['PaymentMethod']} "
                f"({highest['Churn Rate']:.2f}% churn rate)."
            )

    st.markdown("**Suggested business actions:**")
    st.write(
        "- Review customer experience for high-churn contract groups."
    )
    st.write(
        "- Investigate service quality and support issues."
    )
    st.write(
        "- Test retention offers for customers showing churn risk."
    )
    st.write(
        "- Monitor churn rate regularly before and after retention campaigns."
    )

    st.caption(
        "These are associations in the dataset, not proof of causation."
    )


# =========================================================
# 12. CUSTOMER PREDICTION
# =========================================================
elif page == "Customer Prediction":

    st.header("🤖 AI Customer Churn Prediction")

    st.write(
        "Enter customer details to estimate whether the customer "
        "may leave the service."
    )

    if model is None:
        st.error("Prediction model is not available.")
        st.info(
            "Check that churn_model.pkl exists inside models/ "
            "or in the project root."
        )
        st.stop()

    st.markdown("---")

    with st.form("customer_prediction_form"):

        st.subheader("Customer Profile")

        c1, c2 = st.columns(2)

        with c1:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            tenure = st.slider(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=1000.0,
                value=70.0,
                step=1.0
            )

        with c2:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                max_value=100000.0,
                value=float(tenure * monthly),
                step=10.0
            )

        submitted = st.form_submit_button(
            "🔮 Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "Gender": gender,
            "SeniorCitizen": senior,
            "Tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total_charges,
            "Contract": contract,
            "InternetService": internet,
            "PaymentMethod": payment
        }])

        expected_features = model_features or [
            "Gender", "SeniorCitizen", "Tenure",
            "MonthlyCharges", "TotalCharges",
            "Contract", "InternetService", "PaymentMethod"
        ]

        missing_features = [
            col for col in expected_features
            if col not in customer.columns
        ]

        if missing_features:
            st.error(
                f"Model input features are missing: {missing_features}"
            )
        else:
            try:
                customer = customer[expected_features]

                prediction = model.predict(customer)[0]

                probability = None

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(customer)[0]
                    classes = list(model.classes_)

                    if 1 in classes:
                        probability = (
                            probabilities[classes.index(1)] * 100
                        )

                st.markdown("---")
                st.subheader("Prediction Result")

                r1, r2 = st.columns(2)

                if int(prediction) == 1:
                    r1.error("⚠️ Customer is predicted to Churn")
                else:
                    r1.success("✅ Customer is predicted to Stay")

                if probability is not None:
                    r2.metric(
                        "Churn Probability",
                        f"{probability:.2f}%"
                    )

                    st.progress(
                        min(max(float(probability) / 100, 0), 1)
                    )

                st.info(
                    "This is a model estimate based on the entered "
                    "customer information, not a guarantee."
                )

                result = customer.copy()
                result["Predicted_Churn"] = int(prediction)

                if probability is not None:
                    result["Churn_Probability_Percent"] = probability

                st.dataframe(result, use_container_width=True)

                st.download_button(
                    "Download Prediction",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="customer_churn_prediction.csv",
                    mime="text/csv"
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# =========================================================
# 13. SQL INSIGHTS
# =========================================================
elif page == "SQL Insights":

    st.header("🗄️ SQL Business Intelligence")

    st.write(
        "These SQL queries run on an in-memory SQLite copy "
        "of the currently filtered customer data."
    )

    sql_conn = sqlite3.connect(":memory:")

    try:
        filtered_df.to_sql(
            "customers",
            sql_conn,
            if_exists="replace",
            index=False
        )

        queries = {
            "Total Customers": """
                SELECT COUNT(*) AS Total_Customers
                FROM customers
            """,
            "Churned Customers": """
                SELECT COUNT(*) AS Churned_Customers
                FROM customers
                WHERE LOWER(Churn) = 'yes'
            """,
            "Retained Customers": """
                SELECT COUNT(*) AS Retained_Customers
                FROM customers
                WHERE LOWER(Churn) = 'no'
            """,
            "Churn by Contract": """
                SELECT Contract,
                       COUNT(*) AS Churned_Customers
                FROM customers
                WHERE LOWER(Churn) = 'yes'
                GROUP BY Contract
                ORDER BY Churned_Customers DESC
            """,
            "Average Monthly Charges": """
                SELECT Churn,
                       ROUND(AVG(MonthlyCharges), 2)
                       AS Average_Monthly_Charges
                FROM customers
                GROUP BY Churn
            """,
            "Churn by Payment Method": """
                SELECT PaymentMethod,
                       COUNT(*) AS Churned_Customers
                FROM customers
                WHERE LOWER(Churn) = 'yes'
                GROUP BY PaymentMethod
                ORDER BY Churned_Customers DESC
            """
        }

        selected_query = st.selectbox(
            "Choose SQL Analysis",
            list(queries.keys())
        )

        st.code(queries[selected_query], language="sql")

        result_df = pd.read_sql_query(
            queries[selected_query],
            sql_conn
        )

        st.subheader("SQL Query Result")
        st.dataframe(result_df, use_container_width=True)

    except Exception as e:
        st.error(f"SQL analysis error: {e}")

    finally:
        sql_conn.close()


# =========================================================
# 14. DATASET EXPLORER
# =========================================================
elif page == "Dataset Explorer":

    st.header("📁 Customer Dataset Explorer")

    a, b, c = st.columns(3)

    a.metric("Total Records", f"{len(df):,}")
    b.metric("Total Columns", len(df.columns))
    c.metric("Filtered Records", f"{len(filtered_df):,}")

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df.head(100),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Missing Value Report")

    missing_data = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": [
            int(df[col].isna().sum())
            for col in df.columns
        ],
        "Missing Percentage": [
            round(df[col].isna().mean() * 100, 2)
            for col in df.columns
        ]
    })

    st.dataframe(
        missing_data,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Filtered Customer Data",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_customer_churn.csv",
        mime="text/csv"
    )


# =========================================================
# 15. MODEL INFORMATION
# =========================================================
elif page == "Model Information":

    st.header("🧠 Machine Learning Model Information")

    if model is None:
        st.error(model_error or "Model is not available.")
    else:
        st.success("Trained machine learning model loaded.")

        st.metric("Model Algorithm", model_name)

        st.markdown("---")

        st.subheader("Model Input Features")

        if model_features:
            st.dataframe(
                pd.DataFrame({
                    "Feature": model_features
                }),
                use_container_width=True
            )
        else:
            st.info(
                "Feature list was not stored separately in the model file."
            )

        st.markdown("---")

        if hasattr(model, "named_steps"):
            st.write(
                "Pipeline Steps:",
                list(model.named_steps.keys())
            )

        st.info(
            "The application uses the saved trained pipeline. "
            "It does not retrain the model when the dashboard opens."
        )

        st.caption(
            "Evaluate model performance on independent data before "
            "using predictions for real business decisions."
        )


# =========================================================
# 16. FOOTER
# =========================================================
st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#43D9E8;
        padding:12px;
        font-size:14px;
        font-weight:600;">
        CUSTOMER CHURN INTELLIGENCE |
        PYTHON • SQL • MACHINE LEARNING • STREAMLIT
    </div>
    """,
    unsafe_allow_html=True
)
