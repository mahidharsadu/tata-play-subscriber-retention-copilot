# Tata Play Subscriber Retention & Support Copilot

## Overview

This project uses synthetic Tata Play subscriber data to build a system that can help identify subscribers who may leave and support the retention team.

The project includes data cleaning, SQL queries, machine learning, subscriber segmentation, recharge prediction and a support copilot.

The main goal is to understand subscriber behaviour, predict churn, identify subscribers who need attention and provide useful information to the support team.

All monetary values are in Indian Rupees (INR).

---

## Reproduce

### Requirements

- Python 3.12.10
- The libraries listed in `requirements.txt`

The project uses a virtual environment to keep its Python libraries separate from other projects.

### Create and activate the virtual environment

Run these commands in Windows PowerShell from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install the required libraries

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The `requirements.txt` file was generated using:

```powershell
python -m pip freeze > requirements.txt
```

### Generate the data

Run:

```powershell
python generate_data.py
```

Expected output:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

The supplied `generate_data.py` and `mock_llm.py` files were kept unchanged.

### Run Part A

Run these commands from the project root directory:

```powershell
python audit_raw.py
python clean_data.py
python store_data.py
python sql/run_queries.py
```

### Run Part B

```powershell
python churn_prediction.py
```

### Run Part C

```powershell
python segmentation.py
```

Part D commands will be added after its implementation is complete.

---

# Part A — Data Foundation: Audit, Clean, Store, Query

## A1. Audit the raw data

Before cleaning the data, I used pandas to check the raw subscriber and recharge datasets.

The audit checked the number of rows and columns, data types, missing values, duplicate rows, unique IDs, invalid values and inconsistent spellings.

### Dataset shapes

| Dataset | Rows | Columns |
|---|---:|---:|
| Subscribers | 2,415 | 17 |
| Recharges | 13,055 | 6 |

### Subscriber data types

| Column | Data type |
|---|---|
| subscriber_id | str |
| city | str |
| plan_id | str |
| tenure_months | int64 |
| age | float64 |
| payment_mode | str |
| auto_renew | str |
| add_on_count | int64 |
| monthly_recharge_inr | int64 |
| hours_watched_per_week | float64 |
| hd_hours_per_week | float64 |
| sports_hours_per_week | float64 |
| channels_watched | int64 |
| support_calls_90d | int64 |
| closure_request_logged | str |
| next_cycle_recharge_inr | float64 |
| churned | int64 |

### Subscriber missing values

| Column | Missing count | Missing % |
|---|---:|---:|
| subscriber_id | 0 | 0.00% |
| city | 0 | 0.00% |
| plan_id | 0 | 0.00% |
| tenure_months | 0 | 0.00% |
| age | 99 | 4.10% |
| payment_mode | 116 | 4.80% |
| auto_renew | 0 | 0.00% |
| add_on_count | 0 | 0.00% |
| monthly_recharge_inr | 0 | 0.00% |
| hours_watched_per_week | 0 | 0.00% |
| hd_hours_per_week | 0 | 0.00% |
| sports_hours_per_week | 0 | 0.00% |
| channels_watched | 0 | 0.00% |
| support_calls_90d | 0 | 0.00% |
| closure_request_logged | 0 | 0.00% |
| next_cycle_recharge_inr | 516 | 21.37% |
| churned | 0 | 0.00% |

### Recharge data types

| Column | Data type |
|---|---|
| recharge_id | str |
| subscriber_id | str |
| recharge_date | str |
| amount_inr | str |
| status | str |
| channel | str |

### Recharge missing values

| Column | Missing count | Missing % |
|---|---:|---:|
| recharge_id | 0 | 0.00% |
| subscriber_id | 0 | 0.00% |
| recharge_date | 0 | 0.00% |
| amount_inr | 0 | 0.00% |
| status | 0 | 0.00% |
| channel | 0 | 0.00% |

### Other audit findings

| Check | Subscribers | Recharges |
|---|---:|---:|
| Exact duplicate rows | 15 | 60 |
| Distinct IDs | 2,400 subscriber IDs | 12,995 recharge IDs |
| Invalid values | 6 invalid ages | 366 invalid amounts |
| Inconsistent spellings | 22 city spellings; 6 auto-renew spellings | 6 status spellings |
| Other findings | 99 blank ages; 116 blank payment modes; 516 blank next-cycle recharge values | 10 orphan subscriber records |

An age was treated as invalid if it was below 10 or above 100.

## A2. Clean the subscriber data

I used pandas to clean the subscriber dataset.

The following steps were completed:

1. Removed 15 exact duplicate rows, leaving 2,400 subscribers.
2. Standardised city names by removing extra spaces and ignoring differences in letter case.
3. Changed alternative city names to their standard names:
   - Bangalore to Bengaluru
   - Bombay to Mumbai
   - Madras to Chennai
   - Calcutta to Kolkata
   - New Delhi to Delhi
   - Hyd to Hyderabad
4. Standardised `auto_renew` values to `Yes` and `No`.
5. Changed ages outside the 10–100 range into missing values.
6. Kept missing values without filling them.

### Clean subscriber results

| Check | Result |
|---|---:|
| Final subscriber rows | 2,400 |
| Missing age values | 104 |
| Missing payment mode values | 114 |
| Churned subscribers | 514 |
| Churn percentage | 21.42% |

### Subscribers by city

| City | Count |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

### Auto-renew distribution

| Auto-renew | Count |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

## A3. Clean the recharge data

I cleaned the recharge dataset using the following steps:

1. Removed 60 exact duplicate rows.
2. Removed 10 rows whose subscriber IDs were not present in the cleaned subscriber dataset.
3. Changed recharge status values to lowercase.
4. Converted `amount_inr` into numeric values.
5. Rebuilt amounts that could not be converted into numbers using the matching subscriber's `monthly_recharge_inr`.
6. Converted `recharge_date` into a date format.

### Clean recharge results

| Check | Result |
|---|---:|
| Original recharge rows | 13,055 |
| Duplicate rows removed | 60 |
| Orphan rows removed | 10 |
| Final recharge rows | 12,985 |
| Invalid amounts rebuilt | 364 |
| Remaining invalid amounts | 0 |

### Recharge status distribution

| Status | Count |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |
| **Total** | **12,985** |

Total successful recharge amount: **INR 6,457,573**.

### Missing-value handling

No missing values were filled in Part A. Existing missing values were kept, and invalid ages were changed into missing values.

Missing-value imputation was done later inside the Part B machine learning pipeline. This was done after splitting the data so that information from the validation and test sets would not affect the values learned during preprocessing.

## A4. Store the cleaned data in SQLite

The cleaned datasets were saved as CSV files.

| File | Description |
|---|---|
| `data/clean/subscribers.csv` | Cleaned subscriber data |
| `data/clean/recharges.csv` | Cleaned recharge data |
| `data/clean/plans.csv` | Plans copied without changes |

I used SQLite and pandas `DataFrame.to_sql()` to store the three datasets in `data/tataplay.db`.

### Database verification

| Database table | Rows |
|---|---:|
| subscribers | 2,400 |
| recharges | 12,985 |
| plans | 6 |

All three tables were created and checked successfully.

## A5. SQL queries

I wrote four SQL queries in `sql/queries.sql` and ran them using `sql/run_queries.py`.

Only successful recharges were used in these queries.

### Q1 — Revenue by plan

The first query joins the subscriber, recharge and plan tables.

It uses:

- `SUM()` to calculate total revenue.
- `AVG()` to calculate the average recharge amount.
- `COUNT(DISTINCT subscriber_id)` to count subscribers.

The results are sorted by total revenue from highest to lowest.

| Plan | Total revenue (INR) | Average recharge (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Checking the result using pandas**

I also checked the Premium plan result using pandas `groupby()`:

```python
premium = recharges[
    recharges["status"] == "success"
].merge(
    subscribers[["subscriber_id", "plan_id"]],
    on="subscriber_id"
).merge(
    plans,
    on="plan_id"
)

print(
    premium.groupby("plan_name")["amount_inr"]
    .agg(["sum", "mean"])
)
```

The Premium plan has total revenue of INR 1,471,199 and an average recharge amount of INR 860.35.

### Q2 — Subscribers who never successfully recharged

I used a `LEFT JOIN` to find subscribers who did not have any successful recharge. I then selected rows where the recharge key was `NULL`.

| Result | Count |
|---|---:|
| Subscribers who never successfully recharged | 76 |
| Subscribers with tenure of 0 months | 68 |

A `LEFT JOIN` keeps all subscribers, even if they do not have a matching successful recharge.

An `INNER JOIN` would leave out these 76 subscribers because it only returns rows with matching records in both tables.

### Q3 — Ranking within each city

I first calculated the total successful recharge amount for each subscriber.

Then I used `RANK()`, `DENSE_RANK()` and `ROW_NUMBER()` to rank subscribers within each city, starting with the highest spender.

I also used `subscriber_id` to break ties for `ROW_NUMBER()`.

**Number of subscribers with RANK() = 1**

| City | Count |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

`ROW_NUMBER() = 1` returns exactly one subscriber per city.

**First four Kolkata rows**

| Subscriber ID | Total spending (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

`RANK()` gives the same rank to subscribers with equal spending and leaves gaps after ties. `DENSE_RANK()` also gives the same rank to ties but does not leave gaps. `ROW_NUMBER()` gives every row a different number.

For finding all top spenders in each city, `RANK()` is useful because it includes everyone tied for first place. `ROW_NUMBER()` would return only one subscriber.

### Q4 — Running total

The fourth query lists every successful recharge for subscriber `TP00010` and calculates a running total using:

```sql
SUM(amount_inr) OVER (
    ORDER BY recharge_date, recharge_id
)
```

| Result | Value |
|---|---:|
| Number of recharge rows | 5 |
| Final running total (INR) | 2,490 |

The final running total is INR 2,490.

---

# Part B — Churn Prediction You Can Trust

## B1. Understand the prediction problem

The aim of Part B is to identify subscribers who may cancel their Tata Play subscription in April 2026.

The retention team can use these predictions to contact subscribers and offer suitable deals before they leave.

| Question | Answer |
|---|---|
| What decision does the prediction support? | Whether a subscriber should receive a retention offer. |
| Who uses the prediction? | The retention team. |
| Target column | `churned` |
| Target type | Binary classification: 0 = stayed, 1 = churned. |
| Cost of a missed churner | INR 1,200 |
| Cost of an unnecessary offer | INR 300 |

### Class balance

| Class | Subscribers |
|---|---:|
| Stayed (0) | 1,886 |
| Churned (1) | 514 |
| **Total** | **2,400** |

The overall churn rate is **21.42%**.

## B2. Build the modelling table

I created a shared feature-building function in `features.py`. This function builds the features needed by the churn prediction model and is also used in later parts of the project.

Recharge features were calculated using data available up to **31 March 2026**.

Three new features were created:

| Feature | Description |
|---|---|
| `n_success_6m` | Number of successful recharges in the previous six months |
| `n_failed_6m` | Number of failed recharges in the previous six months |
| `recency_days` | Number of days between 31 March 2026 and the last successful recharge |

Subscribers without recharge rows received zero for both recharge counts. Subscribers without a successful recharge had a missing value for `recency_days`.

There were **76 missing recency values**.

### Model features

**Numeric features (12)**

`tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`

**Categorical features (4)**

`city`, `plan_id`, `payment_mode`, `auto_renew`

The modelling table contains 2,400 rows and 21 columns.

## B3. Split the data

I used `train_test_split`, stratification and `random_state=42` to divide the data into training, validation and test sets.

First, 20% of the data was kept for testing. The remaining data was divided into training and validation sets.

| Dataset | Rows | Churned subscribers |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The three sets were used for different purposes:

- **Training set:** Used to fit preprocessing steps and train the models.
- **Validation set:** Used to compare models, tune parameters and choose the alert threshold.
- **Test set:** Used for the final evaluation after model selection.

## B4. Check for data leakage

I identified two columns that would not be available when making a real churn prediction:

- `closure_request_logged`
- `next_cycle_recharge_inr`

These columns were excluded from the normal model features.

I also compared a Random Forest model with and without these columns.

| Experiment | Validation accuracy | Validation churn F1 |
|---|---:|---:|
| With leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.823 | 0.514 |

The model with leakage columns gives much higher scores because it uses information that would not be available at prediction time. This makes its results unreliable for real-world use.

For this reason, the leakage columns were not used in the final model.

## B5. Preprocess the data

I used a `ColumnTransformer` to preprocess numeric and categorical features.

| Feature type | Preprocessing |
|---|---|
| Numeric | `SimpleImputer(strategy="median")` followed by `StandardScaler` |
| Categorical | `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")` |

The preprocessing steps were fitted using only the training data. The same fitted steps were then applied to the validation and test data.

### Preprocessing results

| Check | Result |
|---|---:|
| Output feature columns | 31 |
| Learned median age | 38.0 |
| Scaler mean of tenure_months | 22.65 |
| Full-data mean of tenure_months | 22.46 |
| Missing values after training transformation | 0 |
| Missing values after validation transformation | 0 |
| Missing values after test transformation | 0 |

The scaler mean is different from the full-data mean because the scaler was fitted using only the training rows.

There were no missing values after preprocessing.

## B6. Compare the baseline and other models

I compared a majority-class baseline, Logistic Regression, Decision Tree and Random Forest.

The models were evaluated on the validation set using accuracy, precision, recall and F1.

### Model results

| Model | Training accuracy | Validation accuracy | Validation precision | Validation recall | Validation F1 |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline | — | 0.785 | — | — | 0.000 |
| Logistic Regression | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision Tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Random Forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

The majority-class baseline always predicts that a subscriber will stay. It gets an accuracy of 0.785 because most subscribers stayed, but its churn F1 score is zero because it does not identify any churners.

The Decision Tree and Random Forest both achieve perfect training accuracy, but their validation scores are lower. This shows that they are overfitting the training data.

### Decision Tree depth experiment

I tested Decision Tree depths from 1 to 10 to see how the depth affects its performance.

| Maximum depth | Training accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Depth 6 gave the highest validation F1 score of **0.545**.

As the depth increases, training accuracy also increases. However, validation F1 starts to decrease after depth 6. This means that deeper trees are learning more details from the training data but are not performing as well on unseen data.

## B7. Tune the models using cross-validation

I used five-fold stratified cross-validation and `GridSearchCV` to tune Logistic Regression and Random Forest.

The settings were:

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- `GridSearchCV`
- `scoring="f1"`
- Training data only

### Logistic Regression

The following values of `C` were tested:

`0.01, 0.1, 1, 10, 100`

| Result | Value |
|---|---:|
| Best C | 100 |
| Best mean cross-validation F1 | 0.507 |
| Standard deviation | 0.035 |
| Tuned validation F1 | 0.549 |

### Random Forest

The following values were tested:

| Parameter | Values |
|---|---|
| `n_estimators` | 50, 100, 150 |
| `max_depth` | 3, 4, 5, 6, 8 |
| `max_features` | 3, 4, 5 |

There were **45 parameter combinations** and **225 model fits** across the five folds.

| Result | Value |
|---|---:|
| Best `n_estimators` | 100 |
| Best `max_depth` | 8 |
| Best `max_features` | 5 |
| Best mean cross-validation F1 | 0.439 |
| Standard deviation | 0.061 |
| Tuned validation F1 | 0.540 |

Logistic Regression had a lower standard deviation of 0.035 compared with 0.061 for Random Forest. This means its cross-validation results were more consistent across the folds.

## B8. Choose the alert threshold using business cost

I used the following formula to calculate the business cost:

**Total cost = (1,200 × missed churners) + (300 × unnecessary offers)**

Thresholds from 0.10 to 0.90, in steps of 0.05, were tested using validation probabilities.

### Validation threshold results

| Model | Selected threshold | Validation cost (INR) |
|---|---:|---:|
| Logistic Regression | 0.20 | 56,400 |
| Random Forest | 0.30 | 53,100 |

Random Forest was selected because it had the lower validation business cost.

### Final test results

After selecting the models and thresholds, I evaluated both models on the test set.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Selected threshold | 0.20 | 0.30 |
| True negatives | 275 | 310 |
| False positives | 102 | 67 |
| False negatives | 17 | 29 |
| True positives | 86 | 74 |
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1 score | 0.591 | 0.607 |
| Total test cost (INR) | 51,000 | 54,900 |

### Comparison with other policies

| Policy | Test cost (INR) |
|---|---:|
| No action | 123,600 |
| Offer everyone | 113,100 |
| Selected Random Forest | 54,900 |

### Selected model: Random Forest

I selected Random Forest because it had the lower validation business cost of INR 53,100, compared with INR 56,400 for Logistic Regression.

Logistic Regression performed better in test recall and test cost, but the model was selected using validation results, not test results. Random Forest also had a higher test F1 score of 0.607 and precision of 0.525.

Its test cost of INR 54,900 is below the required limit of INR 74,160. Its recall and F1 score also meet the required values.

### Test acceptance checks

| Requirement | Required | Random Forest result |
|---|---:|---:|
| Test cost | ≤ INR 74,160 | INR 54,900 |
| Recall | ≥ 0.55 | 0.718 |
| F1 score | ≥ 0.50 | 0.607 |

All three test requirements were met.

## B9. Feature importance and model interpretation

### Top five Random Forest features

I used `feature_importances_` and the preprocessing pipeline's `get_feature_names_out()` to find the five most important features.

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `num__support_calls_90d` | 0.196122 |
| 2 | `num__recency_days` | 0.090646 |
| 3 | `num__tenure_months` | 0.081846 |
| 4 | `num__n_success_6m` | 0.078591 |
| 5 | `num__hd_hours_per_week` | 0.066802 |

The number of support calls in the last 90 days is the most important feature in the Random Forest model. Recharge recency and subscriber tenure are also important when predicting churn.

### Logistic Regression coefficients

| Feature | Coefficient | Business interpretation |
|---|---:|---|
| `num__support_calls_90d` | +1.0747 | More support calls are linked to higher predicted churn risk. |
| `num__tenure_months` | −0.5112 | Longer subscriber tenure is linked to lower predicted churn risk. |
| `num__n_failed_6m` | +0.2111 | More failed recharges are linked to higher predicted churn risk. |

A positive coefficient increases the predicted log-odds of churn, while a negative coefficient decreases them, keeping the other features constant.

## B10. Save and reload the model

I saved the selected Random Forest pipeline using `joblib.dump()`.

The model was saved to:

`outputs/churn_model.joblib`

I then loaded it again using `joblib.load()` and generated predictions to check whether the results were the same.

### Model reload verification

```text
MODEL RELOAD VERIFICATION
Identical predictions: True
Test scores rows: 480
Test scores columns: ['subscriber_id', 'churn_probability', 'churned']
```

The predictions were identical after reloading the model. This confirms that the saved model can reproduce the original predictions.

### Test scores

The test predictions were saved to:

`outputs/test_scores.csv`

The file contains 480 test subscribers with these columns:

| Column | Description |
|---|---|
| `subscriber_id` | Subscriber identifier |
| `churn_probability` | Predicted probability of churn |
| `churned` | Actual churn outcome |

### Preventing test-data leakage

The data was used in this order:

1. **Training:** Fit the imputer, scaler, encoder and models. Cross-validation was also performed using training rows.
2. **Validation:** Compare models and select the alert threshold.
3. **Test:** Evaluate the selected models and save the final test predictions.

The imputer, scaler, encoder and threshold selection were not fitted or tuned using test rows.

---

# Part C — Segments, Spend Model and Revenue at Risk

In Part C, I used the cleaned subscriber data from Part A and the test predictions from Part B.

The aim was to group subscribers into useful segments, predict their next-cycle recharge amount and identify subscribers with the highest estimated revenue at risk.

## C1. K-means clustering

I used K-means clustering to group all 2,400 clean subscribers.

The three features used were:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

I standardised these features using `StandardScaler` before applying K-means.

I tested K values from 2 to 8 using `n_init=10` and `random_state=42`.

### Inertia and silhouette results

| K | Inertia | Silhouette score |
|---:|---:|---:|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

### Choosing K = 4

I selected K=4 because it gives four groups that are easier to understand and use for business decisions. The inertia decreases as K increases because more clusters allow subscribers to be grouped closer to their centroids. K=2 has the highest silhouette score because two broad groups are relatively well separated, but these groups are less useful for detailed business actions. K=8 has lower inertia because it uses more clusters, but a lower inertia alone does not mean that the clustering is better.

## C2. Segment profiles and new-subscriber assignment

After choosing K=4, I checked the size and average values of each segment.

The `churned` column was used only to describe the segments. It was not used as an input when building the K-means model.

### Segment profiles

| Segment ID | Segment name | Subscribers | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Regular Value | 593 | 23.58 | 7.08 | 301.33 | 22% |
| 1 | Loyal Engaged | 543 | 34.16 | 22.24 | 559.73 | 13% |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 11% |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 33% |

### Recommended actions

| Segment | Recommended action |
|---|---|
| Regular Value | Offer relevant add-ons to increase subscriber engagement and value. |
| Loyal Engaged | Maintain loyalty through service benefits and engagement offers. |
| Premium | Provide premium support and loyalty benefits to protect high-value subscribers. |
| At-Risk | Give priority to retention calls because this group has the highest churn rate. |

The Premium segment has the highest average monthly recharge of INR 942.32. The At-Risk segment has the highest churn rate of approximately 33%.

The cluster numbers are only labels given by K-means. They do not represent a ranking or order of importance.

### Assigning a new subscriber

I tested the model with a new subscriber who had the following details:

| Feature | Value |
|---|---:|
| Tenure | 4 months |
| Weekly viewing hours | 15 |
| Monthly recharge | INR 520 |

I first scaled the new subscriber's values using the fitted `StandardScaler`. Then I calculated the Euclidean distance between the new subscriber and each cluster centroid.

### Distance to each segment

| Segment | Distance |
|---|---:|
| Regular Value | 1.708 |
| Loyal Engaged | 2.094 |
| Premium | 3.117 |
| At-Risk | 0.153 |

The nearest centroid is the At-Risk segment, with a distance of approximately 0.153.

I also checked the result using `kmeans.predict()`. It returned the same segment.

**Manual assignment and K-means prediction agree: True.**

### Saved segment file

All subscriber segment assignments were saved to:

`outputs/segments.csv`

The file contains 2,400 rows and these columns:

- `subscriber_id`
- `segment_id`
- `segment_name`

## C3. Correlation and recharge prediction

### A. Correlation matrix

I calculated the correlation matrix for four viewing-related features:

- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`

| Feature | Hours watched | HD hours | Sports hours | Channels watched |
|---|---:|---:|---:|---:|
| Hours watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels watched | 0.938 | 0.921 | 0.891 | 1.000 |

### Pairs with absolute correlation above 0.9

| Feature pair | Correlation |
|---|---:|
| Hours watched and HD hours | 0.979 |
| Hours watched and sports hours | 0.947 |
| Hours watched and channels watched | 0.938 |
| HD hours and sports hours | 0.927 |
| HD hours and channels watched | 0.921 |

These results show that several viewing features are strongly related and contain some overlapping information. Correlation does not mean that one feature causes another.

### B. Predicting next-cycle recharge

I used only subscribers with `churned = 0` to train and test the recharge prediction models.

The target column was `next_cycle_recharge_inr`.

The seven input features were:

1. `monthly_recharge_inr`
2. `tenure_months`
3. `hours_watched_per_week`
4. `hd_hours_per_week`
5. `sports_hours_per_week`
6. `channels_watched`
7. `support_calls_90d`

I split the data using `train_test_split(test_size=0.2, random_state=42)`.

| Dataset | Rows |
|---|---:|
| Training | 1,508 |
| Testing | 378 |

I compared three regression models. Each model used `StandardScaler` followed by the regression algorithm in a pipeline.

The three models were:

- Linear Regression
- Ridge Regression
- Lasso Regression with `max_iter=10000`

I used `GridSearchCV` with five-fold cross-validation and R² scoring to find the best alpha for Ridge and Lasso.

The alpha values tested were:

`0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100`

### Regression results

| Model | Best alpha | Cross-validation R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | Not applicable | Not reported | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.994 | 0.993 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.994 | 0.993 | 20.11 | 24.65 |

All three models gave very similar test results. Lasso had the lowest test MAE and RMSE, but the difference between the models was small.

The scaler and regression model were kept together in pipelines during cross-validation. This means scaling was fitted separately inside each training fold.

### C. Lasso zero coefficients

Lasso reduced the following coefficients to exactly zero:

| Feature | Lasso coefficient |
|---|---:|
| `tenure_months` | 0 |
| `hours_watched_per_week` | 0 |
| `channels_watched` | 0 |

Lasso uses L1 regularisation, which can reduce some coefficients to zero and remove those features from the model. When features are strongly correlated, they may contain similar information, so Lasso may keep some features and remove others.

### D. Stability experiment

I tested how stable the regression coefficients were when the training data changed.

I created five random samples, each containing 80% of the training rows. The random states were 0, 1, 2, 3 and 4.

For each sample, I fitted:

- A `StandardScaler` and `LinearRegression` pipeline.
- A `StandardScaler` and `Ridge(alpha=30)` pipeline.

I then calculated the population standard deviation using `np.std(ddof=0)` for the standardised `hours_watched_per_week` coefficient across the five models.

### Stability results

| Model | Standard deviation of coefficient |
|---|---:|
| Linear Regression | 1.95 |
| Ridge Regression (`alpha=30`) | 0.90 |

Ridge has a smaller standard deviation than Linear Regression. This means its coefficient changes less when the training sample changes. When features are strongly correlated, individual Linear Regression coefficients can be unstable, so it is important to be careful when interpreting them. Ridge helps make these coefficients more stable through regularisation.

## C4. Revenue at risk

I used the 480 test subscribers from Part B for the revenue-at-risk analysis.

The best Ridge pipeline was trained using subscribers who had not churned. I used it to predict the next-cycle recharge amount for all 480 test subscribers, including subscribers who had already churned.

I calculated revenue at risk using:

**Revenue at risk = Churn probability × Predicted next-cycle recharge**

The results were sorted from highest to lowest revenue at risk. I then selected the top 15 subscribers.

### Saved retention priority file

The results were saved to:

`outputs/retention_priority.csv`

The file contains 15 rows and these columns:

- `subscriber_id`
- `churn_probability`
- `predicted_next_recharge_inr`
- `revenue_at_risk_inr`
- `segment_name`
- `churned`

### Top 15 retention priorities

| Subscriber ID | Churn probability | Predicted recharge (INR) | Revenue at risk (INR) | Segment | Churned |
|---|---:|---:|---:|---|---:|
| TP00798 | 0.817617 | 973.55 | 795.995 | Premium | 1 |
| TP02346 | 0.727023 | 1,012.06 | 735.795 | Premium | 1 |
| TP02228 | 0.582773 | 1,194.10 | 695.887 | Premium | 1 |
| TP00923 | 0.531902 | 1,298.76 | 690.812 | Premium | 1 |
| TP00986 | 0.704551 | 908.66 | 640.195 | At-Risk | 1 |
| TP00453 | 0.575806 | 1,037.07 | 597.152 | At-Risk | 1 |
| TP00061 | 0.688686 | 866.39 | 596.668 | At-Risk | 1 |
| TP01620 | 0.653276 | 893.39 | 583.633 | At-Risk | 1 |
| TP00188 | 0.657227 | 784.09 | 515.325 | Loyal Engaged | 1 |
| TP02317 | 0.442878 | 1,116.04 | 494.271 | Premium | 1 |
| TP01548 | 0.366243 | 1,320.75 | 483.714 | Premium | 0 |
| TP01015 | 0.402137 | 1,195.13 | 480.604 | Premium | 0 |
| TP00834 | 0.651290 | 726.82 | 473.372 | At-Risk | 1 |
| TP00447 | 0.443485 | 1,059.25 | 469.761 | At-Risk | 0 |
| TP02113 | 0.745417 | 621.59 | 463.345 | Loyal Engaged | 1 |

### Revenue-at-risk summary

| Result | Value |
|---|---:|
| Priority subscribers selected | 15 |
| Total revenue at risk (INR) | 8,716.53 |
| Subscribers who actually churned | 12 |
| Percentage who churned | 80% |

Out of the 15 selected subscribers, 12 actually churned. This is above the required minimum of 9 subscribers.

**Important limitation:** The priority list uses test subscribers whose actual churn outcomes are already known. It shows how the revenue-at-risk method works, but it is not a forward-looking evaluation.

### Part C conclusion

Part C created four subscriber segments and compared three models for predicting next-cycle recharge. It also checked the relationships between viewing features and tested how stable the regression coefficients were.

Finally, it calculated revenue at risk and saved the 15 highest-priority subscribers.

The two required output files were created:

- `outputs/segments.csv`
- `outputs/retention_priority.csv`

---

# Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

To be completed.

---

# Limitations and Next Steps

This project uses synthetic subscriber data, so the results may not fully represent real Tata Play subscriber behaviour.

The churn model and recharge prediction model were tested using the available dataset. Their performance should be checked again using newer data before they are used in a real business setting.

The revenue-at-risk list uses test subscribers whose actual churn outcomes are already known. It is useful for demonstrating the method, but it should not be treated as a live prediction of future revenue loss.

Part D will add ticket classification, ticket information extraction, policy-based answers and retention briefs. Further improvements could include testing the system on real data, monitoring model performance and updating the models as subscriber behaviour changes.