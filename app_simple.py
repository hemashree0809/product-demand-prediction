import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ------------------ UI HEADER ------------------
st.set_page_config(page_title="Product Demand Prediction", layout="wide")

st.title("Product Demand Prediction App")
st.markdown("Predict product demand using Machine Learning")

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    data = pd.read_csv("simple_train.csv")
    
    # Encode categorical variables
    le_product = LabelEncoder()
    le_category = LabelEncoder()
    
    data['Product_encoded'] = le_product.fit_transform(data['Product'])
    data['Category_encoded'] = le_category.fit_transform(data['Category'])
    
    # Store encoders for later use
    return data, le_product, le_category

data, le_product, le_category = load_data()

# Prepare data for modeling
data_processed = data.drop(['Product', 'Category'], axis=1)
X = data_processed.drop('Quantity', axis=1)
y = data_processed['Quantity']

st.subheader("Dataset Preview")
col1, col2 = st.columns(2)

with col1:
    st.write("**Original Data:**")
    st.dataframe(data.head())

with col2:
    st.write("**Processed Data:**")
    st.dataframe(data_processed.head())

# ------------------ TRAIN MODEL ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeRegressor(max_depth=10, random_state=42)
model.fit(X_train, y_train)

# ------------------ MODEL PERFORMANCE ------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")
col1, col2 = st.columns(2)

col1.metric("MAE", round(mae, 2))
col2.metric("R² Score", round(r2, 2))

# ------------------ GRAPH ------------------
st.subheader("Actual vs Predicted")

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_test[:200], y_pred[:200], alpha=0.6)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel("Actual Quantity")
ax.set_ylabel("Predicted Quantity")
ax.grid(True, alpha=0.3)
st.pyplot(fig)

# ------------------ FEATURE IMPORTANCE ------------------
st.subheader("Feature Importance")

importance = model.feature_importances_
features = X.columns

fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.barh(features, importance)
ax2.set_xlabel("Importance")
ax2.grid(True, alpha=0.3)
st.pyplot(fig2)

# ------------------ USER INPUT ------------------
st.subheader("Predict Demand")

col1, col2 = st.columns(2)

with col1:
    # Product selection
    product_options = list(le_product.classes_)
    selected_product = st.selectbox("Select Product", product_options)
    
    # Price input
    price = st.slider("Price ($)", float(data['Price'].min()), float(data['Price'].max()), float(data['Price'].mean()))

with col2:
    # Category selection (auto-updates based on product)
    category_options = list(le_category.classes_)
    selected_category = st.selectbox("Select Category", category_options)
    
    # Discount input
    discount = st.slider("Discount (%)", float(data['Discount'].min()), float(data['Discount'].max()), float(data['Discount'].mean()))

# ------------------ PREDICTION ------------------
if st.button("Predict Demand"):
    # Encode the selected product and category
    product_encoded = le_product.transform([selected_product])[0]
    category_encoded = le_category.transform([selected_category])[0]
    
    # Create input dataframe
    input_data = {
        'Price': price,
        'Discount': discount,
        'Product_encoded': product_encoded,
        'Category_encoded': category_encoded
    }
    
    input_df = pd.DataFrame([input_data])
    
    # Make prediction
    prediction = model.predict(input_df)
    
    st.success(f"Predicted Demand: {int(prediction[0])} units")
    
    # Display input summary
    st.info(f"""
    **Input Summary:**
    - Product: {selected_product}
    - Category: {selected_category}
    - Price: ${price:.2f}
    - Discount: {discount}%
    """)

# ------------------ DATA INSIGHTS ------------------
st.subheader("Data Insights")

col1, col2 = st.columns(2)

with col1:
    st.write("**Category Distribution:**")
    category_counts = data['Category'].value_counts()
    st.bar_chart(category_counts)

with col2:
    st.write("**Price vs Quantity:**")
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    ax3.scatter(data['Price'], data['Quantity'], alpha=0.6)
    ax3.set_xlabel("Price ($)")
    ax3.set_ylabel("Quantity")
    ax3.grid(True, alpha=0.3)
    st.pyplot(fig3)

# ------------------ SAMPLE PREDICTIONS ------------------
st.subheader("Sample Predictions")

if st.button("Show Sample Predictions"):
    sample_data = data.sample(5)
    predictions = model.predict(sample_data[['Price', 'Discount', 'Product_encoded', 'Category_encoded']])
    
    results_df = pd.DataFrame({
        'Product': sample_data['Product'],
        'Category': sample_data['Category'],
        'Price': sample_data['Price'],
        'Discount': sample_data['Discount'],
        'Actual Quantity': sample_data['Quantity'],
        'Predicted Quantity': predictions.astype(int)
    })
    
    st.dataframe(results_df)
