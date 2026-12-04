"""The purpose of cleanCSV.py is to clean the raw Kaggle IT support ticket dataset
and split it into a held-out evaluation set and a knowledge base.
It has functionalities such as filtering for English tickets, removing incomplete records,
assigning unique primary keys, and sampling a balanced test set across categories.
"""
import os
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SOURCE_FILE = BASE_DIR / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
RANDOM_SEED = 42        # Fixed seed so the exact same evaluation tickets are sampled on reruns
TICKETS_PER_TYPE = 50   # 50 tickets across 4 categories creates a 200-ticket evaluation set


# The purpose of prepare_data() is to filter, clean, assign IDs, and split the dataset
# so that evaluation tickets never leak into the RAG knowledge base.
def prepare_data():
    df = pd.read_csv(SOURCE_FILE)
    columns = ["subject", "body", "answer", "type", "priority"]
    required = set(columns + ["language"])

    if missing := required - set(df.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # 1. Keep English tickets and strip extra whitespace from text fields.
    english = df.loc[df["language"].eq("en"), columns].copy()

    for col in columns:
        english[col] = english[col].fillna("").astype(str).str.strip()

    # Keep tickets with missing subjects, but drop any record missing
    # a question body, historical answer, or category type.
    before = len(english)
    english = english.loc[
        english["body"].ne("")
        & english["answer"].ne("")
        & english["type"].ne("")
    ].reset_index(drop=True)

    # Assign a sequential integer ticket_id to serve as the primary key in MySQL and FAISS
    english.insert(0, "ticket_id", range(1, len(english) + 1))

    # 2. Create a balanced evaluation sample across all four ticket categories.
    expected_types = {"Incident", "Request", "Problem", "Change"}

    if set(english["type"].unique()) != expected_types:
        raise ValueError("Unexpected ticket types in dataset.")

    if (english["type"].value_counts() < TICKETS_PER_TYPE).any():
        raise ValueError("Not enough tickets in a category.")

    test_sample = (
        english.groupby("type", group_keys=False)
        .sample(n=TICKETS_PER_TYPE, random_state=RANDOM_SEED)
        .sort_values("ticket_id")
    )

    # Drop evaluation rows from the knowledge base so the system cannot retrieve exact test tickets
    knowledge_base = (
        english.drop(index=test_sample.index)
        .sort_values("ticket_id")
    )

    # 3. Save the full cleaned dataset and both disjoint splits to CSV files.
    english.to_csv(
        BASE_DIR / "cleaned_english_tickets.csv", index=False
    )
    test_sample.to_csv(
        BASE_DIR / "100_test_tickets.csv", index=False
    )
    knowledge_base.to_csv(
        BASE_DIR / "knowledge_base_tickets.csv", index=False
    )

    print(f"English tickets before cleaning: {before:,}")
    print(f"Clean tickets: {len(english):,}")
    print(f"Evaluation tickets: {len(test_sample):,}")
    print(test_sample["type"].value_counts().sort_index())
    print(f"Knowledge-base tickets: {len(knowledge_base):,}")


# The purpose of test_gemini_baseline() is to run a quick single-question smoke test
# against the Gemini API without RAG context to verify API connectivity.
def test_gemini_baseline(user_question):
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY first.")

    client = genai.Client(api_key=api_key)

    prompt = (
        "You are an IT help desk assistant. "
        f"Answer this user's issue: {user_question}"
    )

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    return response.text or ""


if __name__ == "__main__":
    prepare_data()

    # Uncomment to test one Gemini response:
    # print(test_gemini_baseline(
    #     "My centralized account portal is offline."
    # ))