import pandas as pd

def build_features(subscribers, recharges):

    # Set the date for feature calculation
    cutoff_date = pd.Timestamp("2026-03-31")

    # Convert recharge dates into datetime format
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

    # Select recharges from the last 6 months
    recent_recharges = recharges[(recharges["recharge_date"] <= cutoff_date) & (recharges["recharge_date"] >= cutoff_date - pd.DateOffset(months=6))]

    # Count successful and failed recharges
    recharge_counts = recent_recharges.pivot_table(index="subscriber_id", columns="status", values="recharge_id", aggfunc="count", fill_value=0)

    # Rename the count columns
    recharge_counts = recharge_counts.rename(columns={"success": "n_success_6m","failed": "n_failed_6m"})

    # Calculate the date of the last successful recharge
    successful_recharges = recent_recharges[recent_recharges["status"] == "success"]

    last_recharge = successful_recharges.groupby("subscriber_id")["recharge_date"].max()

    # Calculate recency in days
    recency = (cutoff_date - last_recharge).dt.days

    # Join recharge features to subscriber data
    features = subscribers.merge(recharge_counts, on="subscriber_id", how="left")

    features["recency_days"] = features["subscriber_id"].map(recency)

    # Set missing recharge counts to zero
    features[["n_success_6m", "n_failed_6m"]] = (features[["n_success_6m", "n_failed_6m"]].fillna(0))

    return features
