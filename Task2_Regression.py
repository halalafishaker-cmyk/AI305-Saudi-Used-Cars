import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load Dataset
df = pd.read_csv("UsedCarsSA_Clean_EN.csv")

# Display first 5 rows
print(df.head())

# Display dataset shape
print("Dataset Shape:", df.shape)

# Display column names
print("Columns:", df.columns.tolist())

# Display information
df.info()


# Task 2: Feature Selection

X = df.drop(columns=['Price'])
y = df['Price']

print("Features:")
print(X.columns.tolist())

print("\nTarget:")
print(y.name)

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)


# Check zero prices

print("Number of cars with Price = 0:")
print((y == 0).sum())

print("\nNumber of cars with Price > 0:")
print((y > 0).sum())



# Remove cars with zero price
df = df[df['Price'] > 0].copy()

# Update Features and Target
X = df.drop(columns=['Price'])
y = df['Price']

print("\nAfter removing zero prices:")
print("Dataset Shape:", df.shape)
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)
print("Zero Prices:", (y == 0).sum())


# Split the data

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# Identify numerical and categorical features

numeric_features = X_train.select_dtypes(
    include=['int64', 'float64']
).columns

categorical_features = X_train.select_dtypes(
    include=['object', 'bool']
).columns

print("\nNumerical Features:", list(numeric_features))
print("Categorical Features:", list(categorical_features))

# Apply preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)


# Task 3: Model Training and Grid Search

# Convert sparse data to dense if needed
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()
    X_test_processed = X_test_processed.toarray()

# Define models and hyperparameters
models = {
    "Linear Regression": (
        LinearRegression(),
        {"fit_intercept": [True, False]}
    ),

    "Decision Tree": (
        DecisionTreeRegressor(random_state=42),
        {"max_depth": [None, 10, 20],
         "min_samples_split": [2, 5]}
    ),

    "Random Forest": (
        RandomForestRegressor(random_state=42, n_jobs=1),
        {"n_estimators": [100, 200],
         "max_depth": [None, 20]}
    ),

    "SVR": (
        SVR(),
        {"kernel": ["rbf"],
         "C": [1, 10],
         "epsilon": [0.1, 0.2]}
    ),

    "MLP Regressor": (
        MLPRegressor(max_iter=300, random_state=42,
                     early_stopping=True),
        {"hidden_layer_sizes": [(64,), (128, 64)],
         "alpha": [0.0001, 0.001]}
    )
}

# Train models using Grid Search
results = []
best_models = {}

for name, (model, params) in models.items():

    print("\nTraining:", name)

    grid = GridSearchCV(
        model,
        params,
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    grid.fit(X_train_processed, y_train)

    best_models[name] = grid.best_estimator_

    predictions = grid.predict(X_test_processed)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

    print("Best Parameters:", grid.best_params_)
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2:", r2)

# Compare all models
results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df.to_string(index=False))


# Select the best model based on lowest RMSE
best_index = results_df["RMSE"].idxmin()
best_name = results_df.loc[best_index, "Model"]
best_model = best_models[best_name]

print("\nBest Regression Model:", best_name)

# Error Analysis
best_predictions = best_model.predict(X_test_processed)
errors = y_test - best_predictions

print("\nError Analysis:")
print("Mean Error:", np.mean(errors))
print("Mean Absolute Error:", np.mean(np.abs(errors)))
print("Maximum Error:", np.max(np.abs(errors)))

# Save the best model and preprocessing
import joblib

joblib.dump(
    {"preprocessor": preprocessor, "model": best_model},
    "best_regression_model.pkl"
)

print("\nBest model and preprocessing saved successfully!")