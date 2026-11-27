import numpy as np
import pandas as pd

# Load cleaned subscriber data
subscribers = pd.read_csv("data/clean/subscribers.csv")

# Check churn counts
print("\nChurn counts:")
print(subscribers["churned"].value_counts())

# Check churn percentages
print("\nChurn percentages:")
print(subscribers["churned"].value_counts(normalize=True) * 100)

# Load cleaned recharge data
recharges = pd.read_csv("data/clean/recharges.csv")

# Import the feature-building function
from features import build_features

# Build the modelling dataset
features = build_features(subscribers, recharges)

# Display the new recharge features
print("\nRecharge features:")
print(features[["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]].head())

# Check missing recency values
print("\nMissing recency values:")
print(features["recency_days"].isna().sum())

# Check the final dataset size
print("\nFinal dataset shape:")
print(features.shape)

# Modeling dataset is now ready for splitting into training, validation, and test sets
from sklearn.model_selection import train_test_split

# Separate the data into training and test sets
train_val, test = train_test_split(
    features,
    test_size=0.2,
    stratify=features["churned"],
    random_state=42
)

# Split the remaining data into training and validation sets
train, validation = train_test_split(
    train_val,
    test_size=0.25,
    stratify=train_val["churned"],
    random_state=42
)

# Display dataset sizes
print("\nDataset split:")
print("Training set:", train.shape)
print("Validation set:", validation.shape)
print("Test set:", test.shape)

# Display churn counts in each set
print("\nChurn counts in each set:")
print("Training:")
print(train["churned"].value_counts())

print("\nValidation:")
print(validation["churned"].value_counts())

print("\nTest:")
print(test["churned"].value_counts())


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Define normal prediction features
numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# Add leakage columns for the first experiment
leak_numeric = numeric_features + ["next_cycle_recharge_inr"]
leak_categorical = categorical_features + ["closure_request_logged"]

# Function to train and evaluate a Random Forest
def test_leakage(numeric_cols, categorical_cols):

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(train[numeric_cols + categorical_cols], train["churned"])

    predictions = model.predict(validation[numeric_cols + categorical_cols])

    print("Accuracy:", round(accuracy_score(validation["churned"], predictions), 3))
    print("F1 score:", round(f1_score(validation["churned"], predictions), 3))


# Experiment 1: With leakage columns
print("\nWITH LEAKAGE COLUMNS")
test_leakage(leak_numeric, leak_categorical)

# Experiment 2: Without leakage columns
print("\nWITHOUT LEAKAGE COLUMNS")
test_leakage(numeric_features, categorical_features)


# Create the preprocessing pipeline
preprocessor_pipeline = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Select normal prediction features
X_train = train[numeric_features + categorical_features]
X_validation = validation[numeric_features + categorical_features]
X_test = test[numeric_features + categorical_features]

# Fit preprocessing on training data only
X_train_processed = preprocessor_pipeline.fit_transform(X_train)

# Transform validation and test data
X_validation_processed = preprocessor_pipeline.transform(X_validation)
X_test_processed = preprocessor_pipeline.transform(X_test)

# Verify no missing values remain after preprocessing
print("\nMISSING VALUE CHECK")

print("Training:", np.isnan(X_train_processed).sum())
print("Validation:", np.isnan(X_validation_processed).sum())
print("Test:", np.isnan(X_test_processed).sum())

# Display the processed dataset sizes
print("\nPreprocessing results:")
print("Training:", X_train_processed.shape)
print("Validation:", X_validation_processed.shape)
print("Test:", X_test_processed.shape)

# Check learned preprocessing values
num_pipeline = preprocessor_pipeline.named_transformers_["num"]

print("\nMedian age:", num_pipeline.named_steps["imputer"].statistics_[1])
print("Mean tenure:", round(num_pipeline.named_steps["scaler"].mean_[0], 2))


from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Create the baseline model
baseline_model = DummyClassifier(strategy="most_frequent")

# Train the model
baseline_model.fit(X_train_processed, train["churned"])

# Predict on validation data
baseline_predictions = baseline_model.predict(X_validation_processed)

# Evaluate the model
print("\nBASELINE MODEL - Most Frequent Class Prediction")
print("Accuracy:", round(accuracy_score(validation["churned"], baseline_predictions), 3))
print("Precision:", round(precision_score(validation["churned"], baseline_predictions, zero_division=0), 3))
print("Recall:", round(recall_score(validation["churned"], baseline_predictions), 3))
print("F1 score:", round(f1_score(validation["churned"], baseline_predictions), 3))


from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
logistic_model = Pipeline([
    ("preprocessor", preprocessor_pipeline),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model
logistic_model.fit(
    X_train,
    train["churned"]
)

# Predict on validation data
logistic_predictions = logistic_model.predict(X_validation)

# Evaluate the model
print("\nLOGISTIC REGRESSION - Maximum Iterations Model - Normal Prediction Features")
print("Accuracy:", round(accuracy_score(validation["churned"], logistic_predictions), 3))
print("Precision:", round(precision_score(validation["churned"], logistic_predictions), 3))
print("Recall:", round(recall_score(validation["churned"], logistic_predictions), 3))
print("F1 score:", round(f1_score(validation["churned"], logistic_predictions), 3))


from sklearn.tree import DecisionTreeClassifier

# Create Decision Tree model
tree_model = Pipeline([
    ("preprocessor", preprocessor_pipeline),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

# Train the model
tree_model.fit(X_train, train["churned"])

# Predict on validation data
tree_predictions = tree_model.predict(X_validation)

# Evaluate the model
print("\nDECISION TREE - Tree-based Model - Normal Prediction Features")
print("Accuracy:", round(accuracy_score(validation["churned"], tree_predictions), 3))
print("Precision:", round(precision_score(validation["churned"], tree_predictions), 3))
print("Recall:", round(recall_score(validation["churned"], tree_predictions), 3))
print("F1 score:", round(f1_score(validation["churned"], tree_predictions), 3))


from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
rf_model = Pipeline([
    ("preprocessor", preprocessor_pipeline),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Train the model
rf_model.fit(X_train, train["churned"])

# Predict on validation data
rf_predictions = rf_model.predict(X_validation)

# Evaluate the model
print("\nRANDOM FOREST - Tree-based Ensemble Model - Normal Prediction Features")
print("Accuracy:", round(accuracy_score(validation["churned"], rf_predictions), 3))
print("Precision:", round(precision_score(validation["churned"], rf_predictions), 3))
print("Recall:", round(recall_score(validation["churned"], rf_predictions), 3))
print("F1 score:", round(f1_score(validation["churned"], rf_predictions), 3))


# Check training accuracy and validation F1
print("\nOVERFITTING CHECK")

print("\nDecision Tree")
print("Training accuracy:", round(tree_model.score(X_train, train["churned"]), 3))
print("Validation F1:", round(f1_score(validation["churned"], tree_predictions), 3))

print("\nRandom Forest")
print("Training accuracy:", round(rf_model.score(X_train, train["churned"]), 3))
print("Validation F1:", round(f1_score(validation["churned"], rf_predictions), 3))


# Test different Decision Tree depths
print("\nDECISION TREE DEPTH EXPERIMENT")

for depth in range(1, 11):

    depth_model = Pipeline([
        ("preprocessor", preprocessor_pipeline),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    depth_model.fit(X_train, train["churned"])

    train_accuracy = depth_model.score(X_train, train["churned"])

    predictions = depth_model.predict(X_validation)

    validation_f1 = f1_score(validation["churned"], predictions)

    print(f"Depth: {depth} | Training accuracy: {round(train_accuracy, 3)} | Validation F1: {round(validation_f1, 3)}")


from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Set up 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define Logistic Regression parameter values
logistic_parameters = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

# Create GridSearchCV
logistic_search = GridSearchCV(
    logistic_model,
    logistic_parameters,
    scoring="f1",
    cv=cv
)

# Train using training data
logistic_search.fit(X_train, train["churned"])

# Display best results
print("\nLOGISTIC REGRESSION TUNING")
print("Best parameters:", logistic_search.best_params_)
print("Best cross-validation F1:", round(logistic_search.best_score_, 3))


# Define Random Forest parameter values
rf_parameters = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

# Create GridSearchCV
rf_search = GridSearchCV(
    rf_model,
    rf_parameters,
    scoring="f1",
    cv=cv
)

# Train using training data
rf_search.fit(X_train, train["churned"])

# Display best results
print("\nRANDOM FOREST TUNING")
print("Best parameters:", rf_search.best_params_)
print("Best cross-validation F1:", round(rf_search.best_score_, 3))


# Get the best tuned models
best_logistic = logistic_search.best_estimator_
best_rf = rf_search.best_estimator_


# Function to find the cheapest threshold
def find_best_threshold(model, X, actual):

    probabilities = model.predict_proba(X)[:, 1]

    best_cost = float("inf")
    best_threshold = None

    for threshold in np.arange(0.10, 0.91, 0.05):

        predictions = (probabilities >= threshold).astype(int)

        missed = ((actual == 1) & (predictions == 0)).sum()
        unnecessary = ((actual == 0) & (predictions == 1)).sum()

        cost = (missed * 1200) + (unnecessary * 300)

        if cost < best_cost:
            best_cost = cost
            best_threshold = round(threshold, 2)

    return best_threshold, best_cost


# Find the best threshold for both models
logistic_threshold, logistic_cost = find_best_threshold(
    best_logistic, X_validation, validation["churned"].values
)

rf_threshold, rf_cost = find_best_threshold(
    best_rf, X_validation, validation["churned"].values
)

print("\nBEST VALIDATION THRESHOLDS")

print("Logistic Regression:")
print("Threshold:", logistic_threshold)
print("Validation cost: ₹", logistic_cost)

print("\nRandom Forest:")
print("Threshold:", rf_threshold)
print("Validation cost: ₹", rf_cost)


# Predict validation data
logistic_predictions = best_logistic.predict(X_validation)
rf_predictions = best_rf.predict(X_validation)


# Logistic Regression cross-validation results
logistic_index = logistic_search.best_index_

print("\nLOGISTIC REGRESSION CV RESULTS")
print("Mean F1:", round(logistic_search.cv_results_["mean_test_score"][logistic_index], 3))
print("Standard deviation:", round(logistic_search.cv_results_["std_test_score"][logistic_index], 3))


# Random Forest cross-validation results
rf_index = rf_search.best_index_

print("\nRANDOM FOREST CV RESULTS")
print("Mean F1:", round(rf_search.cv_results_["mean_test_score"][rf_index], 3))
print("Standard deviation:", round(rf_search.cv_results_["std_test_score"][rf_index], 3))


# Evaluate validation F1
print("\nTUNED MODEL VALIDATION RESULTS")

print("Logistic Regression F1:", round(f1_score(validation["churned"], logistic_predictions), 3))
print("Random Forest F1:", round(f1_score(validation["churned"], rf_predictions), 3))


# Get churn probabilities for Logistic Regression validation data
validation_probabilities = best_logistic.predict_proba(X_validation)[:, 1]

# Actual churn values
actual = validation["churned"].values

# Test different thresholds for Logistic Regression
print("\nLOGISTIC REGRESSION THRESHOLD COST ANALYSIS")

for threshold in np.arange(0.10, 0.91, 0.05):

    predictions = (validation_probabilities >= threshold).astype(int)

    # Missed churners
    missed_churners = ((actual == 1) & (predictions == 0)).sum()

    # Unnecessary offers
    unnecessary_offers = ((actual == 0) & (predictions == 1)).sum()

    # Calculate total business cost
    total_cost = (missed_churners * 1200) + (unnecessary_offers * 300)

    print(f"Threshold: {round(threshold, 2)} | Missed churners: {missed_churners} | Unnecessary offers: {unnecessary_offers} | Total cost: ₹{total_cost}")


# Select the model with the lowest validation business cost
if rf_cost < logistic_cost:
    best_model = best_rf
    best_threshold = rf_threshold
    selected_model_name = "Random Forest"
    validation_cost = rf_cost
else:
    best_model = best_logistic
    best_threshold = logistic_threshold
    selected_model_name = "Logistic Regression"
    validation_cost = logistic_cost

print("\nSELECTED MODEL")
print("Model:", selected_model_name)
print("Threshold:", best_threshold)
print("Validation business cost: ₹", validation_cost)

# Random Forest feature importance
rf_model = best_model.named_steps["classifier"]

feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()

importance = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(importance.head(5))

# Logistic Regression coefficient signs
logistic_model = best_logistic.named_steps["classifier"]

feature_names = best_logistic.named_steps["preprocessor"].get_feature_names_out()
coefficients = logistic_model.coef_[0]

print("\nLOGISTIC REGRESSION COEFFICIENTS")

for feature in [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m"
]:
    index = list(feature_names).index(feature)
    print(feature, ":", coefficients[index])

# Compare both models on test data

print("\nTEST SET MODEL COMPARISON")

for name, model, threshold in [
    ("Logistic Regression", best_logistic, logistic_threshold),
    ("Random Forest", best_rf, rf_threshold)
]:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # Actual test values
    actual = test["churned"].values

    # Confusion matrix counts
    tn = ((actual == 0) & (predictions == 0)).sum()
    fp = ((actual == 0) & (predictions == 1)).sum()
    fn = ((actual == 1) & (predictions == 0)).sum()
    tp = ((actual == 1) & (predictions == 1)).sum()

    # Calculate evaluation metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )

    # Calculate business cost
    cost = (fn * 1200) + (fp * 300)

    print("\n",name)
    print("Threshold:", threshold)
    print("TN:", tn, "| FP:", fp, "| FN:", fn, "| TP:", tp)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1:", round(f1, 3))
    print("Test business cost: ₹", cost)

# Get churn probabilities for test data using the selected model
test_probabilities = best_model.predict_proba(X_test)[:, 1]

# Apply the selected threshold
test_predictions = (test_probabilities >= best_threshold).astype(int)

# Actual test values
test_actual = test["churned"].values


# Calculate evaluation metrics
print("\nFINAL TEST RESULTS")

print("Accuracy:", round(accuracy_score(test_actual, test_predictions), 3))
print("Precision:", round(precision_score(test_actual, test_predictions), 3))
print("Recall:", round(recall_score(test_actual, test_predictions), 3))
print("F1 Score:", round(f1_score(test_actual, test_predictions), 3))


# Calculate business cost
missed_churners = ((test_actual == 1) & (test_predictions == 0)).sum()
unnecessary_offers = ((test_actual == 0) & (test_predictions == 1)).sum()

test_cost = (missed_churners * 1200) + (unnecessary_offers * 300)

print("\nTEST BUSINESS COST")
print("Missed churners:", missed_churners)
print("Unnecessary offers:", unnecessary_offers)
print("Total cost: ₹", test_cost)

print("\nBUSINESS COST COMPARISON")
print("No-action cost: ₹123600")
print("Offer-all cost: ₹113100")
print("Model cost: ₹", test_cost)


import os
import joblib

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# Save the selected model
joblib.dump(best_model, "outputs/churn_model.joblib")

print("\nModel saved successfully!")


# Create test prediction results
test_scores = pd.DataFrame({
    "subscriber_id": test["subscriber_id"].values,
    "churn_probability": test_probabilities,
    "churned": test_actual
})

# Save test predictions
test_scores.to_csv("outputs/test_scores.csv", index=False)

print("Test predictions saved successfully!")
print("Test prediction shape:", test_scores.shape)
print("\nFirst five predictions:")
print(test_scores.head())


# Load the saved model
loaded_model = joblib.load("outputs/churn_model.joblib")

# Generate predictions using the loaded model
loaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

# Compare predictions
print("\nMODEL RELOAD VERIFICATION")

print("Identical predictions:", np.allclose(test_probabilities, loaded_probabilities))

# Verify test scores file
saved_scores = pd.read_csv("outputs/test_scores.csv")

print("Test scores rows:", len(saved_scores))
print("Test scores columns:", list(saved_scores.columns))
