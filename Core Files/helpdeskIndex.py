"""The purpose of helpdeskIndex.py is to build and synchronize the Phase 2
MySQL database and FAISS vector search index from the knowledge-base tickets.
It has functionalities such as checking for test-set leakage, encoding ticket text
with MiniLM, populating MySQL in batches, and atomically saving helpdesk.index.

Usage:
    python helpdeskIndex.py --all
    python helpdeskIndex.py --limit 1000  # smaller development index

Run only when ragLogic.py/Streamlit is stopped; the saved index is replaced.
The MySQL account needs SELECT, INSERT, CREATE, and DELETE on helpdesk_db.*.
"""
import argparse
import os
from pathlib import Path

import faiss
import mysql.connector
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
EMBEDDING_MODEL = "all-MiniLM-L6-v2" # Sentence transformer producing 384-dimensional vectors
SEED = 42                            # Fixed random seed for reproducible --limit subsets


# The purpose of db_connection() is to connect to the local MySQL instance
# using credentials configured in .env.
def db_connection():
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.environ["MYSQL_USER"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.getenv("MYSQL_DATABASE", "helpdesk_db"),
    )


# The purpose of clean_for_embedding() is to replace literal escaped line breaks
# and tabs with spaces so they do not add noise to the text embeddings.
def clean_for_embedding(value):
    """Make literal escaped line breaks less distracting to the embedding model."""
    return str(value).replace("\\r", " ").replace("\\n", " ").replace("\\t", " ").strip()


# The purpose of main() is to validate the knowledge base, generate normalized
# MiniLM embeddings, load tickets into MySQL, and write the synchronized FAISS index.
def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Index the entire knowledge base")
    group.add_argument("--limit", type=int, help="Use a random N-ticket sample")
    args = parser.parse_args()

    knowledge_base = pd.read_csv(BASE_DIR / "knowledge_base_tickets.csv", keep_default_na=False)
    test_set = pd.read_csv(BASE_DIR / "100_test_tickets.csv", keep_default_na=False)
    required = {"ticket_id", "subject", "body", "answer", "type", "priority"}
    if not required.issubset(knowledge_base.columns):
        raise ValueError(f"Knowledge base missing: {sorted(required - set(knowledge_base.columns))}")
    if knowledge_base.ticket_id.duplicated().any():
        raise ValueError("Duplicate ticket_id in knowledge base")
    # Guard against data leakage by ensuring no evaluation ticket ID exists in the knowledge base
    if not set(knowledge_base.ticket_id).isdisjoint(set(test_set.ticket_id)):
        raise ValueError("LEAKAGE: evaluation ticket IDs appear in the knowledge base")
    if not all(knowledge_base.body.astype(str).str.strip()) or not all(knowledge_base.answer.astype(str).str.strip()):
        raise ValueError("Knowledge base contains an empty body or answer")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    subset = (knowledge_base.copy() if args.all else
              knowledge_base.sample(n=min(args.limit, len(knowledge_base)), random_state=SEED))
    subset = subset.sort_values("ticket_id").reset_index(drop=True)
    print(f"Preparing {len(subset):,} indexed tickets; {len(test_set):,} held out for evaluation.")

    # Build the FAISS index in memory first so MySQL stays untouched if embedding fails
    embedding_texts = [
        clean_for_embedding(subject) + "\n" + clean_for_embedding(body)
        for subject, body in zip(subset.subject, subset.body)
    ]
    model = SentenceTransformer(EMBEDDING_MODEL)
    # Normalize vectors to unit length so IndexFlatIP computes exact cosine similarity
    vectors = model.encode(
        embedding_texts, batch_size=32, show_progress_bar=True,
        normalize_embeddings=True, convert_to_numpy=True,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    # IndexIDMap2 maps each vector directly to its MySQL ticket_id primary key
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
    index.add_with_ids(vectors, subset.ticket_id.to_numpy(dtype=np.int64))
    assert index.ntotal == len(subset)

    # Synchronize the MySQL tickets table inside a transaction so partial writes roll back on error
    db = db_connection()
    cursor = db.cursor()
    try:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id INT PRIMARY KEY,
                subject TEXT,
                body TEXT NOT NULL,
                answer TEXT NOT NULL,
                type VARCHAR(50) NOT NULL,
                priority VARCHAR(50)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)
        cursor.execute("DELETE FROM tickets")  # Clear stale records from any prior split
        sql = ("INSERT INTO tickets "
               "(ticket_id, subject, body, answer, type, priority) "
               "VALUES (%s, %s, %s, %s, %s, %s)")
        columns = ["ticket_id", "subject", "body", "answer", "type", "priority"]
        # Insert records in batches of 300 for faster bulk loading
        for start in range(0, len(subset), 300):
            block = subset.iloc[start:start + 300][columns]
            cursor.executemany(sql, [
                (int(ticket_id), subject, body, answer, kind, priority)
                for ticket_id, subject, body, answer, kind, priority
                in block.itertuples(index=False, name=None)
            ])
        cursor.execute("SELECT COUNT(*) FROM tickets")
        actual = int(cursor.fetchone()[0])
        if actual != index.ntotal:
            raise ValueError(f"Database has {actual} tickets, FAISS has {index.ntotal}")
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        cursor.close()
        db.close()

    # Atomically replace helpdesk.index only after MySQL has committed successfully
    temporary = BASE_DIR / "helpdesk.index.tmp"
    faiss.write_index(index, str(temporary))
    os.replace(temporary, BASE_DIR / "helpdesk.index")
    print(f"MySQL and FAISS synchronized: {index.ntotal:,} tickets, {index.d} dimensions")
    print("Note: if running Streamlit, restart it to reload the new index.")


if __name__ == "__main__":
    main()