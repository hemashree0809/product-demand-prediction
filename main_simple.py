# Product Demand Prediction - Machine Learning Model
# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

# 2. Load Dataset
data = pd.read_csv("simple_train.csv")

print("First 5 rows:")
print(data.head())

print("\nColumns in dataset:")
print(data.columns)

# 3. Data Preprocessing
# Encode categorical variables
le_product = LabelEncoder()
le_category = LabelEncoder()

data['Product_encoded'] = le_product.fit_transform(data['Product'])
data['Category_encoded'] = le_category.fit_transform(data['Category'])

# Drop original categorical columns
data_processed = data.drop(['Product', 'Category'], axis=1)

print("\nProcessed data columns:")
print(data_processed.columns)

# 4. Define Features and Target
X = data_processed.drop('Quantity', axis=1)
y = data_processed['Quantity']

print("\nFeatures:")
print(X.columns)

# 5. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# 6. Train Model
model = DecisionTreeRegressor(max_depth=10, random_state=42)
model.fit(X_train, y_train)

# 7. Prediction
y_pred = model.predict(X_test)

# 8. Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("Mean Absolute Error (MAE):", mae)
print("R2 Score:", r2)

# 9. Visualization - Actual vs Predicted
plt.figure(figsize=(10, 6))
plt.scatter(y_test[:200], y_pred[:200], alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Quantity")
plt.ylabel("Predicted Quantity")
plt.title("Actual vs Predicted Quantity")
plt.grid(True, alpha=0.3)
plt.show()

# 10. Feature Importance
importance = model.feature_importances_
features = X.columns

plt.figure(figsize=(10, 6))
plt.barh(features, importance)
plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Feature Importance")
plt.grid(True, alpha=0.3)
plt.show()

# 11. Sample Predictions
print("\nSample Predictions:")
sample_indices = np.random.choice(len(X_test), 5, replace=False)
for i, idx in enumerate(sample_indices):
    actual = y_test.iloc[idx]
    predicted = y_pred[idx]
    product_name = le_product.inverse_transform([int(X_test.iloc[idx]['Product_encoded'])])[0]
    category_name = le_category.inverse_transform([int(X_test.iloc[idx]['Category_encoded'])])[0]
    price = X_test.iloc[idx]['Price']
    discount = X_test.iloc[idx]['Discount']
    
    print(f"\nSample {i+1}:")
    print(f"  Product: {product_name} ({category_name})")
    print(f"  Price: ${price:.2f}, Discount: {discount}%")
    print(f"  Actual Quantity: {actual}")
    print(f"  Predicted Quantity: {int(predicted)}")
    print(f"  Error: {abs(actual - predicted)} units")
