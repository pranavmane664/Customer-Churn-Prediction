
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# Load Data
df = pd.read_csv("data/customer_churn.csv")
saved_data = joblib.load("models/churn_model.pkl")

model = saved_data["model"]
model_name = saved_data["model_name"]

# Custom Styling
st.markdown("""
<style>
.main-title {
    font-size: 34px;
    font-weight: bold;
}
div[data-testid="stMetric"] {
    background-color: #262730;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📊 Customer Analytics")
page = st.sidebar.radio(
    "Dashboard Menu",
    ["Overview", "Churn Analysis", "Predict Customer"]
)

st.sidebar.markdown("---")
st.sidebar.write("Model:", model_name)
st.sidebar.write("Project: Customer Churn Prediction")

# Calculate KPIs
total = len(df)
churned = (df["Churn"] == "Yes").sum()
retained = (df["Churn"] == "No").sum()
churn_rate = churned / total * 100
monthly_charges = df["MonthlyCharges"].sum()

# OVERVIEW
if page == "Overview":

    st.title("📊 Customer Churn Analytics")
    st.caption("Business Intelligence and Customer Retention Dashboard")

    st.subheader("Business Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Retained Customers", f"{retained:,}")
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    col5, col6 = st.columns(2)

    with col5:
        st.metric(
            "Total Monthly Charges",
            f"{monthly_charges:,.2f}"
        )

    with col6:
        st.metric(
            "Average Monthly Charges",
            f"{df['MonthlyCharges'].mean():,.2f}"
        )

    st.divider()

    st.subheader("Customer Churn Distribution")

    col7, col8 = st.columns(2)

    with col7:
        churn_data = df["Churn"].value_counts()
        st.bar_chart(churn_data)

    with col8:
        contract_data = df[df["Churn"] == "Yes"].groupby(
            "Contract"
        ).size()
        st.bar_chart(contract_data)

    st.subheader("Average Monthly Charges by Churn")

    charge_data = df.groupby("Churn")[
        "MonthlyCharges"
    ].mean()

    st.bar_chart(charge_data)

    st.subheader("Customer Data Preview")
    st.dataframe(df.head(20), use_container_width=True)

# CHURN ANALYSIS

elif page == "Churn Analysis":

    st.title("📈 Customer Churn Analysis")
    st.caption("Understand customer churn percentages across different categories.")

    # Contract Churn Percentage
    st.subheader("Churn Rate by Contract")

    contract_rate = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
    )

    st.bar_chart(contract_rate)
    st.dataframe(
        contract_rate.rename("Churn Rate (%)"),
        use_container_width=True
    )

    st.divider()

    # Internet Service Churn Percentage
    st.subheader("Churn Rate by Internet Service")

    internet_rate = (
        df.groupby("InternetService")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
    )

    st.bar_chart(internet_rate)
    st.dataframe(
        internet_rate.rename("Churn Rate (%)"),
        use_container_width=True
    )

    st.divider()

    # Payment Method Churn Percentage
    st.subheader("Churn Rate by Payment Method")

    payment_rate = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
    )

    st.bar_chart(payment_rate)
    st.dataframe(
        payment_rate.rename("Churn Rate (%)"),
        use_container_width=True
    )

    st.divider()

    # Tenure Analysis
    st.subheader("Average Customer Tenure")

    tenure_data = df.groupby("Churn")["Tenure"].mean().round(2)

    st.bar_chart(tenure_data)
    st.dataframe(tenure_data.rename("Average Tenure (Months)"))

    # BUSINESS INSIGHTS & RECOMMENDATIONS

    st.divider()

    st.title("💡 Business Insights & Recommendations")

    # Calculate churn rates
    contract_insights = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
    )

    payment_insights = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
    )

    internet_insights = (
        df.groupby("InternetService")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
    )

    # Highest churn categories
    highest_contract = contract_insights.idxmax()
    highest_payment = payment_insights.idxmax()
    highest_internet = internet_insights.idxmax()

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Highest Churn Contract",
            highest_contract,
            f"{contract_insights.max()}%"
        )

    with col2:
        st.metric(
            "Highest Churn Payment Method",
            highest_payment,
            f"{payment_insights.max()}%"
        )

    st.subheader("Key Business Findings")

    st.write(
        f"1. Customers with {highest_contract} contracts "
        f"have the highest churn rate of "
        f"{contract_insights.max()}%."
    )

    st.write(
        f"2. Customers using {highest_payment} "
        f"have the highest churn rate among payment methods."
    )

    st.write(
        f"3. Customers using {highest_internet} "
        f"have the highest churn rate among internet services."
    )

    st.subheader("Business Recommendations")

    st.success(
        "1. Offer discounts and loyalty rewards "
        "to month-to-month customers."
    )

    st.success(
        "2. Provide special offers to customers "
        "who are likely to leave."
    )

    st.success(
        "3. Improve customer support and service quality."
    )

    st.success(
        "4. Encourage customers to choose long-term contracts."
    )

    st.info(
        "Note: These insights are based on a synthetic "
        "practice dataset."
    )


# PREDICTION
elif page == "Predict Customer":

    st.title("🔮 Customer Churn Prediction")
    st.write("Enter customer information to predict churn.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            tenure = st.slider("Tenure (Months)", 1, 72, 12)
            monthly = st.number_input(
                "Monthly Charges",
                min_value=1.0,
                max_value=200.0,
                value=70.0
            )

        with col2:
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
                    "Credit card",
                    "Bank transfer"
                ]
            )

        submitted = st.form_submit_button("Predict Churn")

    if submitted:

        customer = pd.DataFrame([{
            "Gender": gender,
            "SeniorCitizen": senior,
            "Tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": tenure * monthly,
            "Contract": contract,
            "InternetService": internet,
            "PaymentMethod": payment
        }])

        prediction = model.predict(customer)[0]
        probabilities = model.predict_proba(customer)[0]

        churn_index = list(model.classes_).index(1)
        probability = probabilities[churn_index] * 100

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric("Churn Probability", f"{probability:.2f}%")

        if prediction == 1:
            col2.error("Customer may Churn")
            st.warning("This customer may leave the company.")
        else:
            col2.success("Customer likely to Stay")
            st.info("This customer is predicted to stay.")

        st.caption(
            "Prediction is based on a synthetic practice dataset."
        )
