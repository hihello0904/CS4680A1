import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Andy Quach CS4680 A1

# Load insurance dataset
df = pd.read_csv("insurance.csv")

# Define features: numeric and categorical columns
num = ["age", "bmi", "children"]  # Numeric features
cat = ["sex", "smoker", "region"]  # Categorical features
X = df[num + cat]  # All features
y = df["charges"]  # Target variable (insurance cost)

# Split data into training and test sets (80% train, 20% test)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

# Create preprocessing pipeline
# Standardize numeric features (mean=0, std=1)
# One-hot encode categorical features
pre = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
])

# Define two regression models to compare
models = {
    "LinearRegression": LinearRegression(),  # Basic linear regression
    "Ridge(alpha=10)": Ridge(alpha=10.0)     # Ridge regression with regularization
}

# Train each model and evaluate performance
for name, mdl in models.items():
    # Create pipeline: preprocessing + model
    pipe = Pipeline([("prep", pre), ("model", mdl)])
    
    # Train the model on training data
    pipe.fit(X_tr, y_tr)
    
    # Make predictions on test data
    pred = pipe.predict(X_te)

    # Calculate evaluation metrics
    rmse = mean_squared_error(y_te, pred) ** 0.5  # Root Mean Square Error
    mae  = mean_absolute_error(y_te, pred)         # Mean Absolute Error
    r2   = r2_score(y_te, pred)                   # R-squared (coefficient of determination)

    print(f"\n{name}")
    print(f"RMSE: {rmse:,.2f} | MAE: {mae:,.2f} | R^2: {r2:.3f}")

    # Show sample predictions vs actual values
    preview = pd.DataFrame({
        "Actual ($)":   y_te.reset_index(drop=True).astype(float).map(lambda v: f"${v:,.2f}"),
        "Predicted ($)": pd.Series(pred).astype(float).map(lambda v: f"${v:,.2f}")
    }).head(10)
    print("Sample predictions:")
    print(preview.to_string(index=False))
