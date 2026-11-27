import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load cleaned subscriber data
subscribers = pd.read_csv("data/clean/subscribers.csv")

# Select the three columns used for clustering
features = subscribers[["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]]

# Standardise the features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Test K values from 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(scaled_features)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(scaled_features, labels)

    results.append({
        "K": k,
        "Inertia": round(inertia, 1),
        "Silhouette Score": round(silhouette, 3)
    })

# Display the results
results_table = pd.DataFrame(results)

print("\nK-MEANS CLUSTERING RESULTS")
print(results_table.to_string(index=False))

# Choose the final number of clusters
best_k = 4

# Fit the final K-means model
kmeans = KMeans(
    n_clusters=best_k,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(scaled_features)

# Profile each segment
profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).round(2)

# Convert churn rate into percentage
profile["churn_rate"] = (profile["churn_rate"] * 100).round(2)

print("\nSEGMENT PROFILE")
print(profile)

# Give each segment a business name
segment_names = {
    0: "Regular Value",
    1: "Loyal Engaged",
    2: "Premium",
    3: "At-Risk"
}

subscribers["segment_name"] = subscribers["segment_id"].map(segment_names)

# New subscriber details
new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

# Scale the new subscriber using the fitted scaler
new_scaled = scaler.transform(new_subscriber)

# Calculate distance to every cluster centre
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

print("\nNEW SUBSCRIBER DISTANCES")

for segment_id, distance in enumerate(distances):
    print(segment_id, segment_names[segment_id], round(distance, 3))

# Find the nearest cluster manually
nearest_segment = np.argmin(distances)

print("\nMANUAL ASSIGNMENT")
print("Nearest segment:", nearest_segment)
print("Segment name:", segment_names[nearest_segment])
print("Distance:", round(distances[nearest_segment], 3))

# Confirm using K-means predict
predicted_segment = kmeans.predict(new_scaled)[0]

print("\nK-MEANS PREDICTION")
print("Predicted segment:", predicted_segment)
print("Prediction agrees:", nearest_segment == predicted_segment)

# Save segment results
os.makedirs("outputs", exist_ok=True)

subscribers[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)

print("\nSegments saved successfully!")
print("Total subscribers:", len(subscribers))

# Correlation analysis
correlation_columns = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]

correlation_matrix = subscribers[correlation_columns].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

# Find correlations greater than 0.9 or less than -0.9
print("\nHIGH CORRELATIONS")

for i in range(len(correlation_columns)):
    for j in range(i + 1, len(correlation_columns)):
        value = correlation_matrix.iloc[i, j]

        if abs(value) > 0.9:
            print(f'{correlation_columns[i]} and {correlation_columns[j]}: {round(value, 3)}')

# Prepare data for next-cycle recharge prediction

# Use only subscribers who have not churned
active_subscribers = subscribers[subscribers["churned"] == 0].copy()

# Select the seven required input features
X = active_subscribers[["monthly_recharge_inr","tenure_months","hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","channels_watched","support_calls_90d"]]

# Target variable
y = active_subscribers["next_cycle_recharge_inr"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nRECHARGE PREDICTION DATA")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Input features:", list(X.columns))

# Create the three regression model pipelines

linear_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# Train each model
linear_model.fit(X_train, y_train)
ridge_model.fit(X_train, y_train)
lasso_model.fit(X_train, y_train)

print("\nTHREE REGRESSION MODELS TRAINED")
print("Linear Regression: Completed")
print("Ridge Regression: Completed")
print("Lasso Regression: Completed")

# Tune Ridge Regression
alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# Tune Ridge Regression using a pipeline
ridge_search = GridSearchCV(
    Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ]),
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

ridge_search.fit(X_train, y_train)

# Tune Lasso Regression using a pipeline
lasso_search = GridSearchCV(
    Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(max_iter=10000))
    ]),
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

lasso_search.fit(X_train, y_train)

print("\nHYPERPARAMETER TUNING")
print("Best Ridge alpha:", ridge_search.best_params_["model__alpha"])
print("Best Ridge CV R2:", round(ridge_search.best_score_, 3))

print("Best Lasso alpha:", lasso_search.best_params_["model__alpha"])
print("Best Lasso CV R2:", round(lasso_search.best_score_, 3))

# Evaluate the three models on test data

# Fit the best Ridge and Lasso models
best_ridge = ridge_search.best_estimator_
best_lasso = lasso_search.best_estimator_

# Generate predictions
linear_predictions = linear_model.predict(X_test)
ridge_predictions = best_ridge.predict(X_test)
lasso_predictions = best_lasso.predict(X_test)

# Calculate evaluation metrics
models = {
    "Linear Regression": linear_predictions,
    "Ridge Regression": ridge_predictions,
    "Lasso Regression": lasso_predictions
}

print("\nREGRESSION MODEL EVALUATION")

for name, predictions in models.items():
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("\n",name)
    print("R2 Score:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

# Check Lasso coefficients

lasso_coefficients = best_lasso.named_steps["model"].coef_

print("\nLASSO COEFFICIENTS")

for feature, coefficient in zip(X.columns, lasso_coefficients):
    print(feature, ":", round(coefficient, 6))

print("\nFEATURES WITH ZERO COEFFICIENTS")

for feature, coefficient in zip(X.columns, lasso_coefficients):
    if coefficient == 0:
        print(feature)

# Coefficient stability experiment

linear_coefficients = []
ridge_coefficients = []

for random_state in range(5):

    # Take 80% of the training data
    X_sample = X_train.sample(frac=0.8, random_state=random_state)

    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    linear_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_pipeline.fit(X_sample, y_sample)

    linear_coefficient = (linear_pipeline.named_steps["model"].coef_)

    hours_index = list(X.columns).index("hours_watched_per_week")

    linear_coefficients.append(linear_coefficient[hours_index])

    # Ridge Regression with alpha = 30
    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_pipeline.fit(X_sample, y_sample)

    ridge_coefficient = (ridge_pipeline.named_steps["model"].coef_)

    ridge_coefficients.append(ridge_coefficient[hours_index])

# Calculate population standard deviation
linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nCOEFFICIENT STABILITY")
print("Linear Regression standard deviation:", round(linear_std, 2))
print("Ridge Regression standard deviation:", round(ridge_std, 2))

# --- Load Part B test predictions
test_scores = pd.read_csv("outputs/test_scores.csv")

print("\nPART B TEST PREDICTIONS")
print("Total test subscribers:", len(test_scores))
print("Columns:", list(test_scores.columns))

print("\nFirst five rows:")
print(test_scores.head())

print("\nChurn counts:")
print(test_scores["churned"].value_counts())

# Prepare all 480 test subscribers
# Remove duplicate churned column before merging
test_scores_clean = test_scores.drop(columns=["churned"])

# Merge test predictions with subscriber data
test_subscribers = subscribers.merge(
    test_scores_clean,
    on="subscriber_id"
)

# Select the seven prediction features
test_features = test_subscribers[
    [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d"
    ]
]

# Predict next recharge using the best Ridge model
predicted_recharge = best_ridge.predict(test_features)

# Calculate revenue at risk
test_subscribers["predicted_next_recharge_inr"] = predicted_recharge

test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"]
    * test_subscribers["predicted_next_recharge_inr"]
)

# Sort by highest revenue at risk
priority_subscribers = test_subscribers.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Select required columns
priority_subscribers = priority_subscribers[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save the top 15 subscribers
priority_subscribers.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(priority_subscribers.to_string(index=False))

print("\nREVENUE AT RISK SUMMARY")
print(
    "Total revenue at risk:",
    round(priority_subscribers["revenue_at_risk_inr"].sum(), 2)
)

print(
    "Churned subscribers in top 15:",
    priority_subscribers["churned"].sum()
)

print("\nRetention priority file saved successfully!")