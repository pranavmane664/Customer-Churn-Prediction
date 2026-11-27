# Customer Churn Prediction & Analytics Dashboard

## Project Overview
Customer Churn Prediction & Analytics Dashboard is a Machine Learning and Data Analytics project developed using Python, SQL, Scikit-learn, and Streamlit.

The main objective of this project is to analyze customer behavior, identify churn patterns, and predict whether a customer is likely to leave a company.

This project uses a synthetic dataset of 1,000 customer records for educational and demonstration purposes.

## Objectives
- Analyze customer churn patterns.
- Identify customer groups with higher churn.
- Perform SQL-based customer analysis.
- Build Machine Learning models for churn prediction.
- Develop an interactive Streamlit dashboard.
- Provide business insights and recommendations.

## Technologies Used
- Python
- Pandas
- NumPy
- SQL (SQLite)
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Dataset Description
The dataset contains 1,000 synthetic customer records with the following features:

- CustomerID
- Gender
- SeniorCitizen
- Tenure
- MonthlyCharges
- TotalCharges
- Contract
- InternetService
- PaymentMethod
- Churn

## Project Structure

```text
Customer_Churn_Prediction/
│
├── data/
│   └── customer_churn.csv
│
├── models/
│   └── churn_model.pkl
│
├── generate_data.py
├── sql_analysis.py
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## Project Workflow

1. Dataset Generation: Created a synthetic customer dataset using Python.
2. Data Analysis: Analyzed customer information using Pandas and SQL.
3. Database Management: Used SQLite for storing and querying customer data.
4. Model Training: Trained Logistic Regression and Random Forest models.
5. Model Evaluation: Evaluated models using Accuracy, Precision, Recall, and F1 Score.
6. Dashboard Development: Built an interactive dashboard using Streamlit.
7. Customer Prediction: Used the trained model to predict customer churn probability.

## Machine Learning Algorithms
- Logistic Regression
- Random Forest Classifier

Logistic Regression achieved an F1 Score of 0.5057, while Random Forest achieved an F1 Score of 0.4681 on the test data.

## Dashboard Features

### 1. Overview
- Total Customers
- Churned Customers
- Retained Customers
- Churn Rate
- Monthly Charges
- Data Visualizations

### 2. Churn Analysis
- Churn by Contract
- Churn by Internet Service
- Churn by Payment Method
- Average Customer Tenure
- Business Insights and Recommendations

### 3. Predict Customer
- Enter customer details.
- Predict churn probability.
- View the model prediction.

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd Customer-Churn-Prediction
```

### Step 3: Install Dependencies

```bash
py -m pip install -r requirements.txt
```

### Step 4: Run the Streamlit Dashboard

```bash
py -m streamlit run app.py
```

### Step 5: Open in Browser

```text
http://localhost:8501
```

## How to Run the Project from Scratch

If you want to regenerate the dataset and model, run:

```bash
py generate_data.py
py sql_analysis.py
py train_model.py
py -m streamlit run app.py
```

## Key Learnings
- Python programming
- Data cleaning and preprocessing
- SQL queries and database management
- Exploratory Data Analysis
- Machine Learning model training
- Model evaluation
- Data visualization
- Streamlit dashboard development

## Limitations
- The project uses synthetic data, not real company customer records.
- Model predictions are for educational demonstration only.
- Model performance should be validated on real-world data before business use.

## Future Enhancements
- Use a real-world customer churn dataset.
- Improve model performance through hyperparameter tuning.
- Add more interactive visualizations.
- Deploy the dashboard online.

## Author
Developed as an academic and portfolio project to demonstrate skills in Python, SQL, Machine Learning, and Data Analytics.