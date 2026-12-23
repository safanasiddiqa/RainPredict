
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Load the district-wise rainfall dataset
file_path = "data/raw/rainfall_districtwise_daily_imd.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset dimensions:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())


# Check date coverage
df["Date"] = pd.to_datetime(
    df["Date"],
    format="%d-%m-%Y"
)

print("\nDate Range:")
print("Starting Date:", df["Date"].min())
print("Ending Date:", df["Date"].max())

# Count unique states and districts
print("\nNumber of States:")
print(df["State"].nunique())

print("\nNumber of Districts:")
print(df["District"].nunique())

# Count unique observation dates
print("\nNumber of Unique Dates:")
print(df["Date"].nunique())

# Check duplicate district-date records
duplicates = df.duplicated(
    subset=["State", "District", "Date"]
).sum()

print("\nDuplicate District-Date Records:", duplicates)

# Check target distribution
print("\nDaily Actual Rainfall Statistics:")
print(df["Daily Actual"].describe())

# STEP 10: Rainfall Distribution Analysis

zero_rainfall = (df["Daily Actual"] == 0).sum()

nonzero_rainfall = (df["Daily Actual"] > 0).sum()

print("\n----- RAINFALL DISTRIBUTION -----")

print("Zero Rainfall Instances:", zero_rainfall)

print("Non-Zero Rainfall Instances:", nonzero_rainfall)

print(
    "Zero Rainfall Percentage:",
    round((zero_rainfall / len(df)) * 100, 2), "%"
)

print(
    "Non-Zero Rainfall Percentage:",
    round((nonzero_rainfall / len(df)) * 100, 2), "%"
)

# STEP 12: District-wise Data Analysis

# Count observations for each district
district_counts = df.groupby(
    ["State", "District"]
).size()

print("\n----- DISTRICT-WISE OBSERVATIONS -----")

print("Total State-District Combinations:", len(district_counts))

print("\nDistricts with the Most Observations:")
print(district_counts.sort_values(ascending=False).head(10))

print("\nDistricts with the Fewest Observations:")
print(district_counts.sort_values().head(10))

# Check number of dates for each district
print("\nNumber of Unique Dates per District:")
print(
    df.groupby(["State", "District"])["Date"]
    .nunique()
    .describe()
)

# STEP 13: Data Type and Missing Value Analysis

print("\n----- DATA TYPES -----")
print(df.dtypes)

print("\n----- MISSING VALUES -----")
print(df.isnull().sum())

print("\n----- TOTAL MISSING VALUES -----")
print(df.isnull().sum().sum())

print("\n----- DUPLICATE ROWS -----")
print(df.duplicated().sum())
# STEP 14: Clean Column Names

df.columns = (
    df.columns
    .str.strip()
    .str.replace("\n", "", regex=False)
    .str.replace(" ", "_")
)

print("\n----- CLEANED COLUMN NAMES -----")
print(df.columns.tolist())
# STEP 15: Correct Column Names

df = df.rename(columns={
    "Cumulative_Departue_Per": "Cumulative_Departure_Per",
    "Monthly_Acutual": "Monthly_Actual"
})

# STEP 16: Select Required Columns

selected_columns = [
    "State",
    "District",
    "Date",
    "Daily_Normal",
    "Daily_Actual"
]

df = df[selected_columns]

print("\n----- SELECTED DATASET -----")
print(df.head())

print("\n----- NEW DATASET SHAPE -----")
print(df.shape)

print("\n----- SELECTED COLUMNS -----")
print(df.columns.tolist())
# STEP 17: Extract Date Features

df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfYear"] = df["Date"].dt.day_of_year
print("\n----- DATASET WITH DATE FEATURES -----")
print(df.head())

print("\n----- UPDATED DATASET SHAPE -----")
print(df.shape)
# STEP 18: Sort Dataset by Location and Date

df = df.sort_values(
    by=["State", "District", "Date"]
).reset_index(drop=True)

print("\n----- SORTED DATASET -----")
print(df.head(10))

print("\n----- DATE RANGE -----")
print("Start Date:", df["Date"].min())
print("End Date:", df["Date"].max())
# STEP 19: Check Records Available for Each District

district_records = df.groupby(
    ["State", "District"]
).size()

print("\n----- DISTRICT RECORD COUNT -----")
print(district_records.describe())

print("\n----- DISTRICTS WITH FEWER THAN 100 RECORDS -----")
print(district_records[district_records < 100])

print("\n----- TOTAL NUMBER OF DISTRICTS -----")
print(len(district_records))
# STEP 20: Visualize Daily Rainfall Distribution

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.hist(df["Daily_Actual"], bins=50, edgecolor="black")

plt.title("Distribution of Daily Rainfall")
plt.xlabel("Daily Rainfall (mm)")
plt.ylabel("Number of Observations")

plt.tight_layout()
plt.show()
# STEP 21: Analyze Rainfall Occurrences

zero_rainfall = (df["Daily_Actual"] == 0).sum()
nonzero_rainfall = (df["Daily_Actual"] > 0).sum()

total_records = len(df)

print("\n----- RAINFALL ANALYSIS -----")

print("Zero Rainfall:", zero_rainfall)
print("Non-Zero Rainfall:", nonzero_rainfall)

print("Zero Rainfall Percentage:",
      (zero_rainfall / total_records) * 100)

print("Non-Zero Rainfall Percentage:",
      (nonzero_rainfall / total_records) * 100)
# STEP 22: Analyze Extreme Rainfall Values

print("\n----- RAINFALL STATISTICS -----")
print(df["Daily_Actual"].describe())

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.boxplot(df["Daily_Actual"])

plt.title("Boxplot of Daily Rainfall")
plt.ylabel("Daily Rainfall (mm)")

plt.tight_layout()
plt.show()
print(df["Daily_Actual"].describe())
# STEP 23: Chronological Train-Test Split

# Get all unique dates in sorted order
unique_dates = sorted(df["Date"].unique())

# Select 80% of dates for training
split_index = int(len(unique_dates) * 0.8)

# Find the date separating training and testing
split_date = unique_dates[split_index]

# Create training and testing datasets
train_df = df[df["Date"] < split_date]
test_df = df[df["Date"] >= split_date]

print("\n----- TRAINING DATASET -----")
print("Training Shape:", train_df.shape)
print("Training Start Date:", train_df["Date"].min())
print("Training End Date:", train_df["Date"].max())

print("\n----- TESTING DATASET -----")
print("Testing Shape:", test_df.shape)
print("Testing Start Date:", test_df["Date"].min())
print("Testing End Date:", test_df["Date"].max())
# STEP 24: Separate Input Features and Target

# Select input columns
feature_columns = [
    "State",
    "District",
    "Daily_Normal",
    "Month",
    "Day",
    "DayOfYear"
]

# Training inputs and target
X_train = train_df[feature_columns]
y_train = train_df["Daily_Actual"]

# Testing inputs and target
X_test = test_df[feature_columns]
y_test = test_df["Daily_Actual"]

print("\n----- TRAINING INPUT SHAPE -----")
print(X_train.shape)

print("\n----- TRAINING TARGET SHAPE -----")
print(y_train.shape)

print("\n----- TESTING INPUT SHAPE -----")
print(X_test.shape)

print("\n----- TESTING TARGET SHAPE -----")
print(y_test.shape)

print("\n----- INPUT FEATURES -----")
print(X_train.head())

print("\n----- TARGET VALUES -----")
print(y_train.head())
# STEP 25: Encode Categorical Features

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Identify categorical and numerical columns
categorical_features = ["State", "District"]

numerical_features = [
    "Daily_Normal",
    "Month",
    "Day",
    "DayOfYear"
]

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numerical_features)
    ]
)

# Fit on training data and transform
X_train_encoded = preprocessor.fit_transform(X_train)

# Transform testing data using the same encoder
X_test_encoded = preprocessor.transform(X_test)

print("\n----- ENCODING RESULTS -----")
print("Original Training Shape:", X_train.shape)
print("Encoded Training Shape:", X_train_encoded.shape)

print("Original Testing Shape:", X_test.shape)
print("Encoded Testing Shape:", X_test_encoded.shape)

print("\nEncoding completed successfully!")
# STEP 26: Train Linear Regression Model

from sklearn.linear_model import LinearRegression

# Create the model
lr_model = LinearRegression()

# Train the model
lr_model.fit(X_train_encoded, y_train)

print("\n----- LINEAR REGRESSION MODEL -----")
print("Model training completed successfully!")

# Predict rainfall on testing data
lr_predictions = lr_model.predict(X_test_encoded)

print("\n----- FIRST 10 PREDICTIONS -----")
print(lr_predictions[:10])

print("\n----- FIRST 10 ACTUAL VALUES -----")
print(y_test.iloc[:10].values)
# STEP 27: Evaluate Linear Regression Model

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

# Calculate evaluation metrics
lr_mae = mean_absolute_error(y_test, lr_predictions)
lr_mse = mean_squared_error(y_test, lr_predictions)
lr_rmse = np.sqrt(lr_mse)
lr_r2 = r2_score(y_test, lr_predictions)

# Display results
print("\n----- LINEAR REGRESSION EVALUATION -----")
print("MAE:", lr_mae)
print("MSE:", lr_mse)
print("RMSE:", lr_rmse)
from sklearn.metrics import r2_score

lr_r2 = r2_score(y_test, lr_predictions)

print("R2 Score:", lr_r2)

# STEP 27: Train Decision Tree Regression Model

from sklearn.tree import DecisionTreeRegressor

# Create the model
dt_model = DecisionTreeRegressor(
    max_depth=10,
    random_state=42
)

# Train the model
dt_model.fit(X_train_encoded, y_train)

print("\n----- DECISION TREE REGRESSION MODEL -----")
print("Model training completed successfully!")

# Predict rainfall on testing data
dt_predictions = dt_model.predict(X_test_encoded)

print("\n----- FIRST 10 PREDICTIONS -----")
print(dt_predictions[:10])

print("\n----- FIRST 10 ACTUAL VALUES -----")
print(y_test.iloc[:10].values)

# STEP 28: Evaluate Decision Tree Regression Model

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

# Calculate MAE
dt_mae = mean_absolute_error(y_test, dt_predictions)

# Calculate MSE
dt_mse = mean_squared_error(y_test, dt_predictions)

# Calculate RMSE
dt_rmse = np.sqrt(dt_mse)

# Calculate R2 Score
dt_r2 = r2_score(y_test, dt_predictions)

# Display evaluation results
print("\n----- DECISION TREE REGRESSION EVALUATION -----")
print("MAE:", dt_mae)
print("MSE:", dt_mse)
print("RMSE:", dt_rmse)
print("R2 Score:", dt_r2)


# STEP 29: Decision Tree Hyperparameter Tuning
# Using Time-Series Cross-Validation

import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor

# Test different tree depths, including deeper trees
depth_values = [3, 5, 7, 10, 15, 20, None]

depth_results = []

print("\n----- DECISION TREE HYPERPARAMETER TUNING -----")

# Get dates in chronological order
dates_array = train_df["Date"].to_numpy()
unique_dates = np.sort(np.unique(dates_array))

# Use 5 time-based validation folds
tscv = TimeSeriesSplit(n_splits=5)

for depth in depth_values:

    fold_mae = []

    for train_date_idx, val_date_idx in tscv.split(unique_dates):

        train_dates = unique_dates[train_date_idx]
        val_dates = unique_dates[val_date_idx]

        # Select rows belonging to each date period
        train_idx = np.where(np.isin(dates_array, train_dates))[0]
        val_idx = np.where(np.isin(dates_array, val_dates))[0]

        # Create Decision Tree
        model = DecisionTreeRegressor(
            max_depth=depth,
            random_state=42
        )

        # Train using earlier dates
        model.fit(
            X_train_encoded[train_idx],
            np.asarray(y_train)[train_idx]
        )

        # Predict later dates
        predictions = model.predict(
            X_train_encoded[val_idx]
        )

        # Calculate MAE
        mae = np.mean(
            np.abs(np.asarray(y_train)[val_idx] - predictions)
        )

        fold_mae.append(mae)

    average_mae = np.mean(fold_mae)

    depth_results.append((depth, average_mae))

    print(
        "Max Depth:", depth,
        "| Average MAE:", round(average_mae, 4)
    )

# Select depth with lowest validation MAE
best_depth = min(depth_results, key=lambda x: x[1])[0]

print("\nBest Decision Tree Depth:", best_depth)
print("Best Average MAE:", min(depth_results, key=lambda x: x[1])[1])

print("\nHyperparameter tuning completed!")

# STEP 30: Train Tuned Decision Tree Model

# Create tuned Decision Tree model
tuned_dt_model = DecisionTreeRegressor(
    max_depth=None,
    random_state=42
)

# Train the model
tuned_dt_model.fit(X_train_encoded, y_train)

print("\n----- TUNED DECISION TREE MODEL -----")
print("Model training completed successfully!")

# Generate predictions
tuned_dt_predictions = tuned_dt_model.predict(X_test_encoded)

print("\n----- FIRST 10 TUNED PREDICTIONS -----")
print(tuned_dt_predictions[:10])

print("\n----- FIRST 10 ACTUAL VALUES -----")
print(y_test.iloc[:10].values)

# STEP 31: Evaluate Tuned Decision Tree Model

# Calculate evaluation metrics
tuned_dt_mae = mean_absolute_error(
    y_test, tuned_dt_predictions
)

tuned_dt_mse = mean_squared_error(
    y_test, tuned_dt_predictions
)

tuned_dt_rmse = np.sqrt(tuned_dt_mse)

tuned_dt_r2 = r2_score(
    y_test, tuned_dt_predictions
)

# Display results
print("\n----- TUNED DECISION TREE EVALUATION -----")
print("MAE:", tuned_dt_mae)
print("MSE:", tuned_dt_mse)
print("RMSE:", tuned_dt_rmse)
print("R2 Score:", tuned_dt_r2)

# STEP 32: Compare All Models

import pandas as pd

comparison_data = {
    "Model": [
        "Linear Regression",
        "Decision Tree (Original)",
        "Decision Tree (Tuned)"
    ],

    "MAE": [
        lr_mae,
        dt_mae,
        tuned_dt_mae
    ],

    "MSE": [
        lr_mse,
        dt_mse,
        tuned_dt_mse
    ],

    "RMSE": [
        lr_rmse,
        dt_rmse,
        tuned_dt_rmse
    ],

    "R2 Score": [
        lr_r2,
        dt_r2,
        tuned_dt_r2
    ]
}

comparison_df = pd.DataFrame(comparison_data)

print("\n----- FINAL MODEL COMPARISON -----")
print(comparison_df.round(4).to_string(index=False))

# STEP 33: Model Performance Comparison Graph

import matplotlib.pyplot as plt

models = [
    "Linear Regression",
    "Decision Tree Original",
    "Decision Tree Tuned"
]

mae_values = [
    lr_mae,
    dt_mae,
    tuned_dt_mae
]

plt.figure(figsize=(9, 5))

plt.bar(models, mae_values)

plt.title("Model Comparison Using MAE")
plt.xlabel("Machine Learning Models")
plt.ylabel("Mean Absolute Error (mm)")

plt.xticks(rotation=15)
plt.tight_layout()

plt.show()
# STEP 34: Actual vs Predicted Rainfall Graph

plt.figure(figsize=(10, 5))

plt.plot(
    y_test.values[:100],
    label="Actual Rainfall",
    marker="o"
)

plt.plot(
    lr_predictions[:100],
    label="Predicted Rainfall",
    marker="x"
)

plt.title("Actual vs Predicted Rainfall")
plt.xlabel("Test Data Samples")
plt.ylabel("Rainfall (mm)")
plt.legend()
plt.tight_layout()
plt.show()

# STEP 35: Dummy Regressor Baseline Model

from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Create the baseline model
dummy_model = DummyRegressor(strategy="mean")

# Train the model
dummy_model.fit(X_train_encoded, y_train)

# Make predictions
dummy_predictions = dummy_model.predict(X_test_encoded)

# Evaluate the model
dummy_mae = mean_absolute_error(y_test, dummy_predictions)
dummy_mse = mean_squared_error(y_test, dummy_predictions)
dummy_rmse = np.sqrt(dummy_mse)
dummy_r2 = r2_score(y_test, dummy_predictions)

print("\n----- DUMMY REGRESSOR BASELINE RESULTS -----")
print("MAE:", dummy_mae)
print("MSE:", dummy_mse)
print("RMSE:", dummy_rmse)
print("R2 Score:", dummy_r2)

comparison_data = {
    "Model": [
        "Linear Regression",
        "Decision Tree (Original)",
        "Decision Tree (Tuned)",
        "Dummy Regressor"
    ],
    "MAE": [
        lr_mae,
        dt_mae,
        tuned_dt_mae,
        dummy_mae
    ],
    "MSE": [
        lr_mse,
        dt_mse,
        tuned_dt_mse,
        dummy_mse
    ],
    "RMSE": [
        lr_rmse,
        dt_rmse,
        tuned_dt_rmse,
        dummy_rmse
    ],
    "R2 Score": [
        lr_r2,
        dt_r2,
        tuned_dt_r2,
        dummy_r2
    ]
}

comparison_df = pd.DataFrame(comparison_data)

print("\n----- FINAL MODEL COMPARISON -----")
print(comparison_df.round(4).to_string(index=False))

# STEP 36: Compare Training and Testing Rainfall Distribution

print("\n----- TRAINING RAINFALL STATISTICS -----")
print(train_df["Daily_Actual"].describe())

print("\n----- TESTING RAINFALL STATISTICS -----")
print(test_df["Daily_Actual"].describe())

# Calculate percentage of zero-rainfall days
train_zero = (train_df["Daily_Actual"] == 0).mean() * 100
test_zero = (test_df["Daily_Actual"] == 0).mean() * 100

print("\n----- ZERO RAINFALL COMPARISON -----")
print("Training zero rainfall (%):", round(train_zero, 2))
print("Testing zero rainfall (%):", round(test_zero, 2))

# Compare average rainfall
print("\n----- AVERAGE RAINFALL COMPARISON -----")
print("Training average:", round(train_df["Daily_Actual"].mean(), 2), "mm")
print("Testing average:", round(test_df["Daily_Actual"].mean(), 2), "mm")

# STEP 37: Monthly Rainfall Analysis

monthly_rainfall = df.groupby("Month")["Daily_Actual"].mean()

print("\n----- MONTHLY AVERAGE RAINFALL -----")
print(monthly_rainfall)

# Plot monthly rainfall
plt.figure(figsize=(9, 5))
monthly_rainfall.plot(kind="bar")

plt.title("Average Daily Rainfall by Month")
plt.xlabel("Month")
plt.ylabel("Average Rainfall (mm)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# STEP 38: Check Training and Testing Date Ranges

print("\n----- TRAINING DATE RANGE -----")
print("Start:", train_df["Date"].min())
print("End:", train_df["Date"].max())

print("\n----- TESTING DATE RANGE -----")
print("Start:", test_df["Date"].min())
print("End:", test_df["Date"].max())

print("\nTraining rows:", len(train_df))
print("Testing rows:", len(test_df))

# STEP 39: Prepare Time-Based Cross Validation

from sklearn.model_selection import TimeSeriesSplit

# Get unique training dates in chronological order
training_dates = sorted(train_df["Date"].unique())

# Create 5 chronological validation splits
tscv = TimeSeriesSplit(n_splits=5)

print("\n----- TIME SERIES VALIDATION FOLDS -----")

for fold, (train_index, val_index) in enumerate(
    tscv.split(training_dates), start=1
):
    fold_train_dates = [
        training_dates[i] for i in train_index
    ]

    fold_val_dates = [
        training_dates[i] for i in val_index
    ]

    print(f"\nFold {fold}")
    print("Training ends:", max(fold_train_dates))
    print("Validation starts:", min(fold_val_dates))
    print("Validation ends:", max(fold_val_dates))

# STEP 40: Decision Tree Tuning Using Time Series Split

from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

feature_columns = [
    "State", "District", "Daily_Normal",
    "Month", "Day", "DayOfYear"
]

categorical_features = ["State", "District"]
numerical_features = [
    "Daily_Normal", "Month", "Day", "DayOfYear"
]

training_dates = sorted(train_df["Date"].unique())

tscv = TimeSeriesSplit(n_splits=5)

depth_values = [3, 5, 7, 10, 15, None]

print("\n----- TIME SERIES DECISION TREE TUNING -----")

for depth in depth_values:

    fold_mae_scores = []

    for train_index, val_index in tscv.split(training_dates):

        fold_train_dates = [
            training_dates[i] for i in train_index
        ]

        fold_val_dates = [
            training_dates[i] for i in val_index
        ]

        fold_train = train_df[
            train_df["Date"].isin(fold_train_dates)
        ]

        fold_val = train_df[
            train_df["Date"].isin(fold_val_dates)
        ]

        X_fold_train = fold_train[feature_columns]
        y_fold_train = fold_train["Daily_Actual"]

        X_fold_val = fold_val[feature_columns]
        y_fold_val = fold_val["Daily_Actual"]

        fold_preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"),
                 categorical_features),
                ("num", "passthrough", numerical_features)
            ]
        )

        model = Pipeline([
            ("preprocessor", fold_preprocessor),
            ("regressor", DecisionTreeRegressor(
                max_depth=depth,
                random_state=42
            ))
        ])

        model.fit(X_fold_train, y_fold_train)

        predictions = model.predict(X_fold_val)

        fold_mae = mean_absolute_error(
            y_fold_val, predictions
        )

        fold_mae_scores.append(fold_mae)

    average_mae = sum(fold_mae_scores) / len(fold_mae_scores)

    print(
        "Max Depth:", depth,
        "| Average MAE:", round(average_mae, 4)
    )

# STEP 41: Train Best Decision Tree Model

best_dt_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", DecisionTreeRegressor(
        max_depth=3,
        random_state=42
    ))
])

# Train using the complete training dataset
best_dt_model.fit(X_train, y_train)

# Predict using the test dataset
best_dt_predictions = best_dt_model.predict(X_test)

# Evaluate the model
best_dt_mae = mean_absolute_error(
    y_test, best_dt_predictions
)

best_dt_mse = mean_squared_error(
    y_test, best_dt_predictions
)

best_dt_rmse = np.sqrt(best_dt_mse)

best_dt_r2 = r2_score(
    y_test, best_dt_predictions
)

print("\n----- BEST DECISION TREE RESULTS -----")
print("Best Max Depth: 3")
print("MAE:", best_dt_mae)
print("MSE:", best_dt_mse)
print("RMSE:", best_dt_rmse)
print("R2 Score:", best_dt_r2)

# FINAL MODEL COMPARISON

comparison_data = {
    "Model": [
        "Linear Regression",
        "Decision Tree (Original)",
        "Decision Tree (Previous Tuned)",
        "Decision Tree (Time Series Tuned)",
        "Dummy Regressor"
    ],

    "MAE": [
        lr_mae,
        dt_mae,
        tuned_dt_mae,
        best_dt_mae,
        dummy_mae
    ],

    "MSE": [
        lr_mse,
        dt_mse,
        tuned_dt_mse,
        best_dt_mse,
        dummy_mse
    ],

    "RMSE": [
        lr_rmse,
        dt_rmse,
        tuned_dt_rmse,
        best_dt_rmse,
        dummy_rmse
    ],

    "R2 Score": [
        lr_r2,
        dt_r2,
        tuned_dt_r2,
        best_dt_r2,
        dummy_r2
    ]
}

comparison_df = pd.DataFrame(comparison_data)

print("\n----- FINAL MODEL COMPARISON -----")
print(comparison_df.round(4).to_string(index=False))

# STEP 42: Final Model Comparison Graph

models = [
    "Linear Regression",
    "Decision Tree Original",
    "Decision Tree Previous Tuned",
    "Decision Tree Time Series Tuned",
    "Dummy Regressor"
]

mae_values = [
    lr_mae,
    dt_mae,
    tuned_dt_mae,
    best_dt_mae,
    dummy_mae
]

plt.figure(figsize=(12, 6))

plt.bar(models, mae_values)

plt.title("Final Model Comparison Using MAE")
plt.xlabel("Machine Learning Models")
plt.ylabel("Mean Absolute Error (mm)")

plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.show()
# STEP 43: Save the Best Model

import joblib

joblib.dump(best_dt_model, "outputs/rainpredict_model.pkl")

print("Best model saved successfully!")
# ==========================================
# K-MEANS CLUSTERING - UNSUPERVISED LEARNING
# ==========================================

print("\n----- K-MEANS CLUSTERING -----")

# Select numerical features for clustering
cluster_features = [
    "Daily_Normal",
    "Daily_Actual",
    "Month",
    "DayOfYear"
]

# Prepare clustering dataset
X_cluster = df[cluster_features].copy()

# Scale the features
scaler = StandardScaler()
X_cluster_scaled = scaler.fit_transform(X_cluster)

print("Clustering dataset prepared successfully!")
print("Original data shape:", X_cluster.shape)
print("Scaled data shape:", X_cluster_scaled.shape)
# Apply K-Means Clustering

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(X_cluster_scaled)

# Add cluster labels to original dataset
df["Rainfall_Cluster"] = cluster_labels

print("\nK-Means clustering completed successfully!")
print("\nCluster Distribution:")
print(df["Rainfall_Cluster"].value_counts().sort_index())
# Analyze the characteristics of each cluster

cluster_summary = df.groupby("Rainfall_Cluster")[
    ["Daily_Normal", "Daily_Actual", "Month", "DayOfYear"]
].mean()

print("\n----- CLUSTER ANALYSIS -----")
print(cluster_summary)
# Evaluate K-Means Clustering

sil_score = silhouette_score(
    X_cluster_scaled,
    cluster_labels,
    sample_size=5000,
    random_state=42
)

print("\n----- K-MEANS EVALUATION -----")
print("Silhouette Score:", sil_score)
# Visualize K-Means Clusters

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.scatter(
    df["Daily_Normal"],
    df["Daily_Actual"],
    c=cluster_labels,
    cmap="viridis",
    alpha=0.5
)

plt.xlabel("Daily Normal Rainfall (mm)")
plt.ylabel("Daily Actual Rainfall (mm)")
plt.title("Rainfall Patterns Using K-Means Clustering")

plt.colorbar(label="Cluster")
plt.grid(True)

plt.show()
# ==========================================
# FINDING THE OPTIMAL NUMBER OF CLUSTERS
# ==========================================

print("\n----- K-MEANS CLUSTER COMPARISON -----")

k_values = [2, 3, 4, 5]
silhouette_scores = []

for k in k_values:

    kmeans_model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans_model.fit_predict(X_cluster_scaled)

    score = silhouette_score(
        X_cluster_scaled,
        labels,
        sample_size=5000,
        random_state=42
    )

    silhouette_scores.append(score)

    print(f"K = {k} | Silhouette Score = {score:.4f}")

best_k = k_values[silhouette_scores.index(max(silhouette_scores))]

print("\nBest Number of Clusters:", best_k)
# ==========================================
# SAVE K-MEANS CLUSTERING RESULTS
# ==========================================

import os

os.makedirs("outputs", exist_ok=True)

df.to_csv(
    "outputs/rainfall_clustered_results.csv",
    index=False
)

print("\nClustering results saved successfully!")
print("File: outputs/rainfall_clustered_results.csv")
# ==========================================
# FINAL PROJECT SUMMARY
# ==========================================

print("\n===================================")
print("       RAINPREDICT SUMMARY")
print("===================================")

print("\nSUPERVISED LEARNING")
print("1. Linear Regression")
print("2. Decision Tree Regression")

print("\nUNSUPERVISED LEARNING")
print("3. K-Means Clustering")

print("\nCLUSTERING RESULTS")
print("Number of Clusters:", best_k)
print("Silhouette Score:", round(max(silhouette_scores), 4))

print("\nTotal Observations:", len(df))

print("\nProject execution completed successfully!")
print("===================================")
# ==========================================
# COMBINED COMPARISON OF THREE ALGORITHMS
# ==========================================

import matplotlib.pyplot as plt

algorithms = [
    "Linear Regression\n(MAE)",
    "Decision Tree\n(MAE)",
    "K-Means\n(Silhouette)"
]

scores = [2.6609, 4.0330, 0.4971]

plt.figure(figsize=(10, 6))

bars = plt.bar(algorithms, scores)

plt.title("RainPredict - Comparison of All Three Algorithms")
plt.ylabel("Evaluation Metric Value")
plt.xlabel("Machine Learning Algorithms")

plt.bar_label(bars, fmt="%.4f")

plt.tight_layout()
plt.savefig("outputs/all_three_algorithms_comparison.png")
plt.show()
# SUPERVISED MODEL COMPARISON GRAPHS

import matplotlib.pyplot as plt

models = ["Linear Regression", "Decision Tree"]

mae = [2.6609, 4.0330]
mse = [17.7290, 131.6557]
rmse = [4.2106, 11.4741]
r2 = [-0.5890, -10.8001]

metrics = [
    ("MAE Comparison", mae, "MAE"),
    ("MSE Comparison", mse, "MSE"),
    ("RMSE Comparison", rmse, "RMSE"),
    ("R2 Score Comparison", r2, "R2 Score")
]

for title, values, ylabel in metrics:
    plt.figure(figsize=(8, 5))
    bars = plt.bar(models, values)

    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Algorithms")
    plt.bar_label(bars, fmt="%.4f")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()
    # K-MEANS CLUSTERING RESULT GRAPHS

import matplotlib.pyplot as plt

# 1. Silhouette Score Comparison
plt.figure(figsize=(8, 5))
bars = plt.bar(
    ["K=2", "K=3", "K=4", "K=5"],
    [0.4848, 0.4971, 0.4372, 0.4360]
)
plt.title("K-Means - Silhouette Score Comparison")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.bar_label(bars, fmt="%.4f")
plt.tight_layout()
plt.show()


# 2. Number of Observations in Each Cluster
cluster_counts = df["Rainfall_Cluster"].value_counts().sort_index()

plt.figure(figsize=(8, 5))
bars = plt.bar(
    cluster_counts.index.astype(str),
    cluster_counts.values
)
plt.title("K-Means - Cluster Distribution")
plt.xlabel("Cluster")
plt.ylabel("Number of Observations")
plt.bar_label(bars)
plt.tight_layout()
plt.show()


# 3. Average Actual Rainfall in Each Cluster
cluster_rainfall = df.groupby("Rainfall_Cluster")["Daily_Actual"].mean()

plt.figure(figsize=(8, 5))
bars = plt.bar(
    cluster_rainfall.index.astype(str),
    cluster_rainfall.values
)
plt.title("K-Means - Average Rainfall per Cluster")
plt.xlabel("Cluster")
plt.ylabel("Average Actual Rainfall (mm)")
plt.bar_label(bars, fmt="%.2f")
plt.tight_layout()
plt.show()