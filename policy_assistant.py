import os
import re
from collections import Counter
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
import pandas as pd
import mock_llm
from llm_client import call_llm

# Create an in-memory ChromaDB client
client = chromadb.Client()

# Create an embedding function
embedding_function = ONNXMiniLM_L6_V2()

# Create a collection using cosine distance
collection = client.create_collection(
    name="tataplay_policies",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

def keyword_baseline(query):
    """Find the policy file with the most matching query keywords."""

    query_words = [
        word for word in re.findall(r"[a-z]+", query.lower())
        if word not in mock_llm.STOP
    ]

    scores = {}

    for filename in os.listdir(policy_folder):
        if filename.endswith(".txt"):

            path = os.path.join(policy_folder, filename)

            with open(path, "r", encoding="utf-8") as file:
                text = file.read().lower()

            document_words = re.findall(r"[a-z]+", text)

            word_counts = Counter(document_words)

            scores[filename] = sum(
                word_counts[word] for word in query_words
            )

    return sorted(scores, key=lambda filename: (-scores[filename], filename))[0]

# Read and split policy documents
policy_folder = "data/policies"

def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks of the specified size."""

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap

    return chunks

documents = []
metadatas = []
ids = []

for filename in os.listdir(policy_folder):
    if filename.endswith(".txt"):
        path = os.path.join(policy_folder, filename)

        with open(path, "r", encoding="utf-8") as file:
            text = file.read()

        chunks = chunk_text(text)

        for chunk_number, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "source": filename,
                "chunk_number": chunk_number
            })
            ids.append(f"{filename}_{chunk_number}")

# Store chunks in ChromaDB
collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)

print("POLICY DOCUMENT PROCESSING")
print("Number of policy files:", len([
    f for f in os.listdir(policy_folder) if f.endswith(".txt")
]))
print("Total chunks stored:", collection.count())
print("Collection name:", collection.name)
print("Distance metric: cosine")

def retrieve(query, k=3):
    """Retrieve the top k policy chunks with cosine similarity scores."""

    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "source": metadata["source"],
            "similarity": 1 - distance,
            "text": document
        })

    return retrieved

# Test policy retrieval
test_question = (
    "My top-up money was deducted but the recharge did not go through. "
    "When will I get it back?"
)

results = collection.query(
    query_texts=[test_question],
    n_results=3
)

print("\nPOLICY RETRIEVAL TEST")
print("Question:", test_question)

for i in range(3):
    distance = results["distances"][0][i]
    similarity = 1 - distance

    print("\nResult:", i + 1)
    print("Source:", results["metadatas"][0][i]["source"])
    print("Similarity:", round(similarity, 3))
    print("Text:", results["documents"][0][i])


def answer_policy_question(question, threshold=0.32):
        
    # Retrieve the three most relevant chunks
    results = retrieve(question, k=3)
    similarity = results[0]["similarity"]

    # Reject questions below the threshold
    if similarity < threshold:
        return (
            "I don't have enough information to answer that.", similarity, results)

    # Combine the retrieved policy chunks
    context_parts = []

    for item in results:
        context_parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
    POLICY ASSISTANT

    You are a Tata Play policy assistant.
    Answer using only the information in the supplied context.
    Do not invent policies, facts, fees or timelines.
    If the context does not contain the answer, say that
    the information is not available in the supplied policies.
    Keep your answer concise.
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}"
            )
        }
    ]

    answer = call_llm(messages)

    return answer, similarity, results


# Evaluate all policy questions
def run_policy_evaluation():
    evaluation = pd.read_csv("data/raw/policy_eval.csv")

    ungrounded_answers = compare_ungrounded_prompt()

    mock_llm.reset()

    evaluation_results = []
    keyword_correct = 0
    keyword_total = 0

    print("\nFULL POLICY EVALUATION")

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        is_answerable = pd.notna(expected_file)
        if is_answerable:
            keyword_total += 1

            keyword_result = keyword_baseline(question)

            if keyword_result == expected_file:
                keyword_correct += 1

        answer, similarity, results = answer_policy_question(question)

        top1_source = results[0]["source"]
        top1_similarity = results[0]["similarity"]

        hit_at_3 = (
            is_answerable
            and expected_file in [item["source"] for item in results]
        )

        rejected = (
            answer == "I don't have enough information to answer that."
        )

        if is_answerable:
            fact_correct = str(expected_fact).lower() in answer.lower()
            answer_correct = fact_correct and not rejected
        else:
            answer_correct = rejected

        evaluation_results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(float(top1_similarity), 3),
            "hit_at_3": hit_at_3,
            "grounded_answer": answer,
            "ungrounded_answer": ungrounded_answers[question]
        })

        print("\nQuestion:", question)
        print("Expected file:", expected_file)
        print("Top-1 source:", top1_source)
        print("Top-1 similarity:", round(float(top1_similarity), 3))
        print("Grounded answer:", answer)
        print("Ungrounded answer:", ungrounded_answers[question])
        print("Hit at 3:", hit_at_3)

    # Save evaluation results
    results_df = pd.DataFrame(evaluation_results)

    os.makedirs("outputs", exist_ok=True)

    results_df.to_csv(
        "outputs/rag_eval.csv",
        index=False
    )

    # Calculate evaluation results
    answerable = results_df[results_df["expected_file"].notna()]
    unanswerable = results_df[results_df["expected_file"].isna()]

    top1_hits = (
        answerable["expected_file"] == answerable["top1_source"]
    ).sum()

    top3_hits = answerable["hit_at_3"].sum()

    print("\nPOLICY EVALUATION SUMMARY")
    print("Total questions:", len(results_df))
    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))

    print("Top-1 retrieval hits:", top1_hits, "of", len(answerable))
    print("Top-3 retrieval hits:", top3_hits, "of", len(answerable))
    print(f"Keyword baseline accuracy: {keyword_correct} of {keyword_total} ({round(keyword_correct / keyword_total * 100, 2)}%)")

    print(
        "Top-1 similarity range:",
        round(answerable["top1_similarity"].min(), 3),
        "to",
        round(answerable["top1_similarity"].max(), 3)
    )

    if len(unanswerable) > 0:
        closest = unanswerable.loc[
            unanswerable["top1_similarity"].idxmax()
        ]
        print("Closest unanswerable question:", closest["question"])
        print("Its top-1 similarity:", closest["top1_similarity"])
    
    print("Mock API calls:", mock_llm._state["calls"])
    print("Saved: outputs/rag_eval.csv")

    return results_df

# Compare grounded and ungrounded answers
def compare_ungrounded_prompt():

    evaluation = pd.read_csv("data/raw/policy_eval.csv")

    mock_llm.reset()

    correct = 0
    ungrounded_answers = {}

    print("\nUNGROUNDED PROMPT EVALUATION")

    for _, row in evaluation.iterrows():

        question = row["question"]
        expected_fact = (
            str(row["expected_fact"])
            if pd.notna(row["expected_fact"])
            else ""
        )

        messages = [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the customer's question."
            },
            {
                "role": "user",
                "content": question
            }
        ]

        answer = call_llm(messages)
        ungrounded_answers[question] = answer

        is_answerable = pd.notna(row["expected_file"])

        if is_answerable:
            is_correct = expected_fact.lower() in answer.lower()
        else:
            is_correct = False
        
        if is_correct:
            correct += 1

        print("\nQuestion:", question)
        print("Answer:", answer)
        print("Correct:", is_correct)

    print("\nUNGROUNDED PROMPT RESULTS")
    answerable_count = evaluation["expected_file"].notna().sum()

    print("Total questions:", len(evaluation))
    print("Answerable questions:", answerable_count)
    print("Correct answers:", correct)
    print("Accuracy:", round(correct / answerable_count * 100, 2), "%")
    print("Mock API calls:", mock_llm._state["calls"])
    return ungrounded_answers

# Test smaller policy chunks
def compare_chunk_sizes():

    small_collection = client.create_collection(
        name="tataplay_policies_small",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    small_documents = []
    small_metadatas = []
    small_ids = []

    for filename in os.listdir(policy_folder):
        if filename.endswith(".txt"):

            path = os.path.join(policy_folder, filename)

            with open(path, "r", encoding="utf-8") as file:
                text = file.read()

            start = 0
            chunk_number = 0

            while start < len(text):
                end = start + 200
                chunk = text[start:end]

                small_documents.append(chunk)
                small_metadatas.append({
                    "source": filename,
                    "chunk_number": chunk_number
                })
                small_ids.append(f"small_{filename}_{chunk_number}")

                chunk_number += 1

                if end >= len(text):
                    break

                start += 200 - 30

    small_collection.add(
        documents=small_documents,
        metadatas=small_metadatas,
        ids=small_ids
    )

    evaluation = pd.read_csv("data/raw/policy_eval.csv")
    answerable = evaluation.dropna(subset=["expected_file"])

    correct = 0
    grounded_correct = 0
    for _, row in answerable.iterrows():

        results = small_collection.query(
            query_texts=[row["question"]],
            n_results=3
        )

        retrieved_files = [
            item["source"] for item in results["metadatas"][0]
        ]

        if row["expected_file"] in retrieved_files:
            correct += 1

        context = ""

        for document, metadata in zip(
            results["documents"][0],
            results["metadatas"][0]
        ):
            context += f"[{metadata['source']}]\n{document}\n\n"

        messages = [
            {
                "role": "system",
                "content": (
                    "POLICY ASSISTANT. Answer using only the supplied "
                    "policy context. If the answer is not in the context, "
                    "say you do not have enough information."
                )
            },
            {
                "role": "user",
                "content": (
                    "CONTEXT:\n"
                    + context
                    + "QUESTION:\n"
                    + row["question"]
                )
            }
        ]

        answer = call_llm(messages)

        expected_fact = str(row["expected_fact"])

        if expected_fact.lower() in answer.lower():
            grounded_correct += 1

    print("\nSMALLER CHUNK EXPERIMENT")
    print("Chunk size: 200")
    print("Overlap: 30")
    print("Total chunks:", small_collection.count())
    print("Correct policy in top 3:", correct, "of", len(answerable))
    print(f'Correct grounded answers: {grounded_correct} of {len(answerable)}')

# Run all evaluations
if __name__ == "__main__":
    run_policy_evaluation()
    compare_chunk_sizes()
