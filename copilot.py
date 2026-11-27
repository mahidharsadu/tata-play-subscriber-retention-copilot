
import os
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
import chromadb
import mock_llm

from collections import Counter
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from features import build_features
from llm_client import call_llm, RetentionBrief


# Load data
priority = pd.read_csv("outputs/retention_priority.csv")
segments = pd.read_csv("outputs/segments.csv")

priority = priority.drop(
    columns=["segment_name"],
    errors="ignore"
)

priority = priority.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

model = joblib.load("outputs/churn_model.joblib")


# Build features
features = build_features(
    subscribers.copy(),
    recharges.copy()
)

priority_features = priority.merge(
    features,
    on="subscriber_id"
)

feature_columns = list(model.feature_names_in_)

X = priority_features[feature_columns]

priority_features["verified_probability"] = (
    model.predict_proba(X)[:, 1]
)

probabilities_match = np.isclose(
    priority_features["churn_probability"],
    priority_features["verified_probability"],
    atol=0.000001
)

print("\nMODEL VERIFICATION")
print(
    "Matching predictions:",
    probabilities_match.sum(),
    "of",
    len(priority)
)

if not probabilities_match.all():
    raise ValueError("Saved churn predictions do not match the model.")


# Get SQL data
connection = sqlite3.connect("data/tataplay.db")

cutoff_date = pd.Timestamp("2026-03-31")

start_date = (
    cutoff_date - pd.DateOffset(months=6)
).strftime("%Y-%m-%d")

subscriber_ids = priority["subscriber_id"].tolist()
placeholders = ",".join(["?"] * len(subscriber_ids))

sql = f"""
SELECT
    s.subscriber_id,
    s.tenure_months AS sql_tenure_months,
    COUNT(r.recharge_id) AS failed_recharges_6m
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'failed'
    AND date(r.recharge_date) >= ?
    AND date(r.recharge_date) <= ?
WHERE s.subscriber_id IN ({placeholders})
GROUP BY s.subscriber_id, s.tenure_months
"""

sql_results = pd.read_sql_query(
    sql,
    connection,
    params=[
        start_date,
        cutoff_date.strftime("%Y-%m-%d")
    ] + subscriber_ids
)

connection.close()

priority_features = priority_features.merge(
    sql_results,
    on="subscriber_id",
    how="left"
)


# Store policy chunks
client = chromadb.Client()

embedding_function = DefaultEmbeddingFunction()

collection = client.create_collection(
    name="retention_brief_policies",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

policy_folder = "data/policies"

documents = []
metadatas = []
ids = []

for filename in os.listdir(policy_folder):

    if filename.endswith(".txt"):

        path = os.path.join(policy_folder, filename)

        with open(path, "r", encoding="utf-8") as file:
            text = file.read()

        start = 0
        chunk_number = 0

        while start < len(text):

            end = start + 400
            chunk = text[start:end]

            documents.append(chunk)

            metadatas.append({
                "source": filename,
                "chunk_number": chunk_number
            })

            ids.append(f"{filename}_{chunk_number}")

            chunk_number += 1

            if end >= len(text):
                break

            start += 400 - 60

collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)


# Call the LLM
def call_retention_model(prompt_value):
    """Convert LangChain messages and call the LLM."""

    prompt_messages = []

    for message in prompt_value.to_messages():

        role = message.type

        if role == "human":
            role = "user"

        elif role == "ai":
            role = "assistant"

        prompt_messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(prompt_messages)


# Build one retention brief
def build_brief(subscriber_id):
    """Build, validate and return one subscriber's retention brief."""

    matching_rows = priority_features[
        priority_features["subscriber_id"] == subscriber_id
    ]

    if matching_rows.empty:
        raise ValueError(
            f"Subscriber not found: {subscriber_id}"
        )

    row = matching_rows.iloc[0]

    probability = float(row["verified_probability"])
    tenure = int(row["sql_tenure_months"])
    failed_count = int(row["failed_recharges_6m"])
    segment_name = row["segment_name"]

    # Get the risk band
    if probability >= 0.40:
        risk_band = "High"

    elif probability >= 0.20:
        risk_band = "Medium"

    else:
        risk_band = "Low"

    # Retrieve policy context
    retrieval_query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure} months tenure and "
        f"{failed_count} failed recharges"
    )

    results = collection.query(
        query_texts=[retrieval_query],
        n_results=3
    )

    policy_context = ""
    retrieved_sources = []

    for document, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):

        policy_context += (
            f"\n[{metadata['source']}]\n{document}\n"
        )

        retrieved_sources.append(metadata["source"])

    # Build subscriber facts
    user_message = f"""FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure}
failed_recharges_6m: {failed_count}
segment: {segment_name}

POLICY CONTEXT:
{policy_context}
"""

    parser = PydanticOutputParser(
        pydantic_object=RetentionBrief
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
RETENTION BRIEF

Create one retention brief using only the supplied
subscriber facts and policy context.

Return one valid JSON object only.

{format_instructions}
"""
        ),
        ("human", "{user_message}")
    ])

    prompt = prompt.partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | call_retention_model

    # Prepare prompt messages
    prompt_value = prompt.invoke({
        "user_message": user_message
    })

    messages = []

    for message in prompt_value.to_messages():

        role = message.type

        if role == "human":
            role = "user"

        elif role == "ai":
            role = "assistant"

        messages.append({
            "role": role,
            "content": message.content
        })

    # Validate the response
    brief = None

    for attempt in range(3):

        answer = ""

        try:

            if attempt == 0:
                answer = chain.invoke({
                    "user_message": user_message
                })

            else:
                answer = call_llm(messages)

            brief = parser.parse(answer)

            break

        except Exception as error:

            if attempt < 2:

                messages.append({
                    "role": "assistant",
                    "content": answer
                })

                messages.append({
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: "
                        f"{str(error)}. "
                        "Please return corrected JSON only."
                    )
                })

            else:

                print(
                    "Manual review:",
                    subscriber_id,
                    error
                )

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(probability, 6),
        "risk_band": risk_band,
        "tenure_months": tenure,
        "failed_recharges_6m": failed_count,
        "segment": segment_name
    }

    if brief is None:

        return {
            "facts": facts,
            "brief": None,
            "consistency_check": False
        }

    # Check policy consistency
    if risk_band == "High" and failed_count >= 3:

        expected_action = "auto-renew setup call"

    elif risk_band == "High" and tenure >= 12:

        expected_action = "loyalty discount of 15 percent"

    elif risk_band == "High":

        expected_action = "free add-on pack for 2 months"

    else:

        expected_action = "no retention offer applies"

    action_correct = (
        expected_action in brief.recommended_action.lower()
    )

    subscriber_correct = (
        brief.subscriber_id == subscriber_id
    )

    band_correct = (
        brief.risk_band == risk_band
    )

    source_correct = (
        brief.policy_source == "retention_offers_policy.txt"
        and brief.policy_source in retrieved_sources
        and brief.policy_source in os.listdir(policy_folder)
    )

    is_consistent = (
        action_correct
        and subscriber_correct
        and band_correct
        and source_correct
    )

    return {
        "facts": facts,
        "brief": brief.model_dump(),
        "consistency_check": is_consistent
    }


# Generate all briefs
def generate_retention_briefs():
    """Generate and save briefs for all priority subscribers."""

    mock_llm.reset()

    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/retention_briefs.jsonl"

    generated = 0
    consistent = 0
    manual_review = 0

    risk_counts = Counter()
    action_counts = Counter()

    with open(output_path, "w", encoding="utf-8") as output:

        for subscriber_id in priority["subscriber_id"]:

            result = build_brief(subscriber_id)

            brief = result["brief"]

            if brief is None:
                manual_review += 1
                continue

            output.write(
                json.dumps(result) + "\n"
            )

            generated += 1

            if result["consistency_check"]:
                consistent += 1

            risk_band = result["facts"]["risk_band"]
            recommended_action = brief["recommended_action"]

            risk_counts[risk_band] += 1
            action_counts[recommended_action] += 1

            print("\nSubscriber:", subscriber_id)
            print("Risk band:", risk_band)
            print("Tenure:", result["facts"]["tenure_months"])
            print(
                "Failed recharges:",
                result["facts"]["failed_recharges_6m"]
            )
            print("Segment:", result["facts"]["segment"])
            print("Recommended action:", recommended_action)
            print("Policy source:", brief["policy_source"])
            print("Consistent:", result["consistency_check"])

    print("\nRETENTION BRIEF RESULTS")
    print("Priority subscribers:", len(priority))
    print("Generated briefs:", generated)
    print("Consistent briefs:", consistent)
    print("Manual review:", manual_review)

    print("\nRISK BAND COUNTS")

    for band, count in risk_counts.items():
        print(band, ":", count)

    print("\nRECOMMENDED ACTION COUNTS")

    for action, count in action_counts.items():
        print(action, ":", count)

    print("\nMock API calls:", mock_llm._state["calls"])
    print("Saved:", output_path)


# Run the program
if __name__ == "__main__":
    generate_retention_briefs()
