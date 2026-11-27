import os
import time
import requests
import mock_llm
import pandas as pd
from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError
import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import PydanticOutputParser

# Pydantic validation model
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool

# Validate retention briefs
class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str

# API settings
URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-4o-mini"

# Choose offline mock mode or live mode
LLM_MODE = os.getenv("LLM_MODE", "mock").lower()

def call_llm(messages, temperature=0.0, max_tokens=300, headers=None, url=None):
    """Send a chat request and handle retries, errors, and token limits."""
    # Use the correct endpoint
    request_url = url or URL

    # Set request headers
    if headers is None:
        if LLM_MODE == "live":
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError("OPENROUTER_API_KEY environment variable is missing.")

            request_headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
        else:
            request_headers = {
                "Authorization": "Bearer offline-test",
                "Content-Type": "application/json"
            }
    else:
        request_headers = headers

    # Prepare the request data
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    # Send the request and retry rate-limited calls
    for attempt in range(4):
        if LLM_MODE == "live":
            response = requests.post(
                request_url,
                headers=request_headers,
                json=payload,
                timeout=30
            )
        else:
            response = mock_llm.post(
                request_url,
                headers=request_headers,
                json=payload,
                timeout=30
            )

        # Handle rate limits
        if response.status_code == 429:
            if attempt < 3:
                wait_time = 0.05 * (2 ** attempt)
                time.sleep(wait_time)
                continue
            raise RuntimeError("Rate limit error: maximum retries exceeded.")

        # Handle other errors
        if response.status_code == 400:
            raise RuntimeError("400 Bad Request: check the request data.")

        if response.status_code == 401:
            raise RuntimeError("401 Unauthorized: check the Authorization header.")

        if response.status_code == 404:
            raise RuntimeError("404 Not Found: check the API URL.")

        if response.status_code != 200:
            raise RuntimeError(
                f"API request failed with status code {response.status_code}."
            )

        # Extract the generated text
        result = response.json()
        choice = result["choices"][0]

        if choice["finish_reason"] == "length":
            print("Warning: The response was cut short because of the token limit.")

        return choice["message"]["content"]

if __name__ == "__main__":

    # Demonstration 1: Missing Authorization header (401)
    print("\nDEMONSTRATION 1: Missing header")
    mock_llm.reset()

    try:
        call_llm(
            messages=[{"role": "user", "content": "Hello"}],
            headers={}
        )
    except RuntimeError as e:
        print(e)

    # Demonstration 2: Incorrect URL (404)
    print("\nDEMONSTRATION 2: Incorrect URL")
    mock_llm.reset()

    try:
        call_llm(
            messages=[{"role": "user", "content": "Hello"}],
            url="https://wrong-url.com"
        )
    except RuntimeError as e:
        print(e)

    # Demonstration 3: Response length limit
    print("\nDEMONSTRATION 3: Token limit")
    mock_llm.reset()

    answer = call_llm(
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=3
    )
    print("Response:", answer)

    # Demonstration 4: Memory test
    print("\nDEMONSTRATION 4: Memory test")
    mock_llm.reset()

    messages = [
        {"role": "user", "content": "What is my name?"}
        ]

    response = call_llm(messages)
    print("Without previous conversation:", response)

    mock_llm.reset()

    messages = [
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"}
        ]

    response = call_llm(messages)
    print("With previous conversation:", response)

    # Demonstration 5: Rate-limit retry test
    print("\nDEMONSTRATION 5: Rate-limit test")
    mock_llm.reset()

    for i in range(30):
        call_llm(
            messages=[
                {"role": "user", "content": f"Hello, request {i + 1}"}
            ]
        )

    print("Successful requests:", 30)
    print("Total mock API calls:", mock_llm._state["calls"])
    print("Rate limits recovered:", mock_llm._state["calls"] - 30)


# Three prompts for ticket classification

WEAK_PROMPT = """
TICKET CLASSIFIER.
Classify the ticket.
"""

STRONG_PROMPT = """
TICKET CLASSIFIER

You are a customer support ticket classifier.
Classify the customer's ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.
Reply with only the label.
Do not explain your answer.
Do not create any new labels.
"""


def build_few_shot_prompt(examples):
    """Build a classifier prompt using the labelled examples."""
    prompt = STRONG_PROMPT + "\nHere are labelled examples:\n"

    for _, example in examples.iterrows():
        prompt += f"Ticket: {example['text']}\n"
        prompt += f"Label: {example['label']}\n"

    return prompt


def call_classifier(prompt_value):
    """Convert LangChain messages and send them to the LLM."""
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

    return call_llm(messages)


def classify_tickets(system_prompt, tickets):
    """Classify tickets using a LangChain prompt and output parser."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket_text}")
    ])

    chain = prompt | call_classifier | StrOutputParser()

    predictions = []

    for _, ticket in tickets.iterrows():
        prediction = chain.invoke({
            "ticket_text": ticket["text"]
        })

        predictions.append(prediction.strip().lower())

    return predictions


def run_classification_experiments():
    """Compare weak, zero-shot, and few-shot ticket classification."""
    # Load the datasets
    tickets = pd.read_csv("data/raw/tickets.csv")
    
    # Exclude the four tickets containing only "..."
    tickets = tickets[tickets["text"].fillna("").str.strip() != "..."].copy()
    
    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    # Build the three prompts
    few_shot_prompt = build_few_shot_prompt(examples)

    prompts = {
        "Weak": WEAK_PROMPT,
        "Zero-shot": STRONG_PROMPT,
        "Few-shot": few_shot_prompt
    }

    results = tickets.copy()
    valid_labels = {"billing", "signal", "plan_change", "cancellation"}

    # Run each experiment independently
    for name, prompt in prompts.items():
        mock_llm.reset()

        print(f"\n{name.upper()} EXPERIMENT")

        predictions = classify_tickets(prompt, tickets)

        valid_count = sum(
            prediction in valid_labels for prediction in predictions
        )

        correct_count = sum(
            prediction == actual
            for prediction, actual in zip(
                predictions, tickets["true_category"]
            )
        )

        rate_limits = mock_llm._state["calls"] - len(tickets)

        results[f"{name.lower().replace('-', '_')}_prediction"] = predictions

        print("Valid labels:", valid_count, "of", len(tickets))
        print("Correct predictions:", correct_count)
        print("Rate limits recovered:", rate_limits)
        print("Total mock API calls:", mock_llm._state["calls"])

        if valid_count > 0:
            accuracy = correct_count / len(tickets) * 100
            print(f"Accuracy: {accuracy:.2f}%")
        else:
            print("Accuracy: Not applicable")

    # Save all predictions
    # Save required predictions
    os.makedirs("outputs", exist_ok=True)

    output = results[
        [
            "ticket_id",
            "true_category",
            "zero_shot_prediction",
            "few_shot_prediction"
        ]
    ].rename(columns={
        "zero_shot_prediction": "zero_shot",
        "few_shot_prediction": "few_shot"
    })

    output.to_csv("outputs/ticket_classification.csv", index=False)
    print("\nSaved: outputs/ticket_classification.csv")

# Testing the TicketRecord validation
def test_ticket_record():
    """Test TicketRecord validation with valid and invalid examples."""
    test_cases = {
        "String urgency": {
            "subscriber_id": "TP00123",
            "category": "billing",
            "urgency": "3",
            "wants_refund": True
        },
        "Invalid urgency": {
            "subscriber_id": "TP00123",
            "category": "billing",
            "urgency": 9,
            "wants_refund": True
        },
        "Invalid category": {
            "subscriber_id": "TP00123",
            "category": "refund",
            "urgency": 3,
            "wants_refund": True
        }
    }

    for name, data in test_cases.items():
        print(f"\n{name}:")

        try:
            record = TicketRecord(**data)
            print("Valid record:", record.model_dump())

        except ValidationError as error:
            for item in error.errors():
                print(
                    "Field:", item["loc"][0],
                    "| Error type:", item["type"]
                )

def extract_ticket(ticket_text):
    """Extract ticket fields using a Pydantic parser and up to two retries."""

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            TICKET EXTRACTOR

            Extract subscriber_id, category, urgency, and wants_refund
            from the customer support ticket.

            {format_instructions}
            """
        ),
        ("human", "{ticket_text}")
    ])

    prompt = prompt.partial(
        format_instructions=parser.get_format_instructions()
    )

    raw_response = {"text": None}

    def capture_response(prompt_value):
        """Call the LLM and retain its raw response for retry feedback."""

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

        response = call_llm(messages)
        raw_response["text"] = response
        return response

    chain = prompt | capture_response | parser

    prompt_value = prompt.invoke({"ticket_text": ticket_text})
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

    for attempt in range(3):
        try:
            if attempt == 0:
                record = chain.invoke({"ticket_text": ticket_text})
            else:
                response = call_llm(messages)
                raw_response["text"] = response
                record = parser.parse(response)

            return (
                record.model_dump(),
                "valid_first_try" if attempt == 0 else "valid_after_retry"
            )

        except Exception as error:
            if attempt < 2:
                messages.append({
                    "role": "assistant",
                    "content": raw_response["text"] or ""
                })

                messages.append({
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: "
                        f"{str(error)}. Please return corrected JSON only."
                    )
                })
            else:
                return None, "manual_review"

def run_extraction_experiment():
    """Extract all tickets and save validated results as JSON Lines."""

    mock_llm.reset()

    tickets = pd.read_csv("data/raw/tickets.csv")
    results = []

    for _, ticket in tickets.iterrows():
        extracted, status = extract_ticket(ticket["text"])

        attempts = {
            "valid_first_try": 1,
            "valid_after_retry": 2,
            "manual_review": 3
        }[status]

        results.append({
            "ticket_id": ticket["ticket_id"],
            "status": status,
            "attempts": attempts,
            "record": extracted
        })

    results_df = pd.DataFrame(results)

    first_try = (results_df["status"] == "valid_first_try").sum()
    after_retry = (results_df["status"] == "valid_after_retry").sum()
    manual_review = (results_df["status"] == "manual_review").sum()

    print("\nTICKET EXTRACTION RESULTS")
    print("Total tickets:", len(results_df))
    print("Valid on first try:", first_try)
    print("Valid after retry:", after_retry)
    print("Manual review:", manual_review)
    print("First-attempt failures:", after_retry + manual_review)

    successful_requests = len(tickets) + after_retry + (2 * manual_review)
    rate_limits = mock_llm._state["calls"] - successful_requests

    print("Rate limits recovered:", rate_limits)
    print("Total mock API calls:", mock_llm._state["calls"])

    with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("Saved: outputs/ticket_extractions.jsonl")
