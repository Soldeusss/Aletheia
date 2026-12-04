"""The purpose of exportEvidence.py is to export the original historical ticket records
that were retrieved during Phase 3 evaluation from the local MySQL database.
It has functionalities such as verifying consistency between answers.jsonl and
human_review.csv, looking up full ticket details in MySQL, and atomically writing
retrieved_evidence.csv for the Streamlit dashboard.

Run after: python reviewPhase3.py --export
Then run:  python exportEvidence.py
No embedding generation, FAISS search, or Gemini API calls are needed.
"""
import csv
import json
from pathlib import Path

# File paths and output columns for exporting retrieved evidence
BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "phase3_results"
REVIEW = RESULTS / "human_review.csv"
ANSWERS = RESULTS / "answers.jsonl"
OUTPUT = RESULTS / "retrieved_evidence.csv"
FIELDS = ["evaluation_ticket_id", "rank", "retrieved_ticket_id", "similarity",
          "type", "subject", "body", "answer"]


# The purpose of load_retrievals() is to read the saved retrieval IDs and similarity
# scores from answers.jsonl and verify that they match the rows in human_review.csv.
def load_retrievals():
    # Use the exact retrievals recorded during evaluation rather than running a new search
    with ANSWERS.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    pairs = {(int(r["ticket_id"]), r["condition"]): r for r in records}
    with REVIEW.open(encoding="utf-8-sig", newline="") as f:
        reviews = list(csv.DictReader(f))
    if not reviews:
        raise ValueError("No completed pairs in the review CSV.")
    rows = []
    seen = set()
    # The idea of this loop is to validate each review row and flatten its top-k retrieved matches
    for review in reviews:
        tid = int(review["ticket_id"])
        if tid in seen:
            raise ValueError(f"Duplicate review ticket: {tid}")
        seen.add(tid)
        if (tid, "baseline") not in pairs or (tid, "rag") not in pairs:
            raise ValueError(f"Review ticket {tid} has no complete saved pair.")
        matches = pairs[(tid, "rag")]["retrieved"]
        saved_ids = [int(m["ticket_id"]) for m in matches]
        review_ids = [int(x.strip()) for x in review["retrieved_ticket_ids"].split(",") if x.strip()]
        if saved_ids != review_ids:
            raise ValueError(f"Retrieved IDs differ between review CSV and answers.jsonl for {tid}.")
        for rank, m in enumerate(matches, 1):
            rows.append({"evaluation_ticket_id": tid, "rank": rank,
                         "retrieved_ticket_id": int(m["ticket_id"]),
                         "similarity": m["score"]})
    return reviews, rows


# The purpose of main() is to query MySQL for every unique retrieved ticket ID
# and safely write the complete evidence table to retrieved_evidence.csv.
def main():
    reviews, rows = load_retrievals()
    ids = sorted({r["retrieved_ticket_id"] for r in rows})
    lookup = {}
    if ids:
        # Reuse the same MySQL connection helper as ragLogic.py
        from ragLogic import mysql_connection
        db = mysql_connection()
        cursor = None
        try:
            cursor = db.cursor(dictionary=True)
            placeholders = ",".join(["%s"] * len(ids))
            cursor.execute(
                f"SELECT ticket_id, type, subject, body, answer FROM tickets "
                f"WHERE ticket_id IN ({placeholders})", tuple(ids))
            lookup = {int(r["ticket_id"]): r for r in cursor.fetchall()}
        finally:
            if cursor is not None:
                cursor.close()
            db.close()
    missing = sorted(set(ids) - set(lookup))
    if missing:
        raise RuntimeError(f"Missing retrieved IDs in local MySQL: {missing}. Nothing exported.")
    # Write to a temporary file first and rename atomically so partial exports never occur
    temp = OUTPUT.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            record = lookup[row["retrieved_ticket_id"]]
            writer.writerow({**row, **{k: record[k] for k in ("type", "subject", "body", "answer")}})
    temp.replace(OUTPUT)
    print(f"Completed pairs: {len(reviews)}")
    print(f"Exported {len(rows)} retrieved records ({len(ids)} unique historical tickets).")
    print(f"Evidence: {OUTPUT}")
    print("Gemini requests: 0")
    print("Evidence reflects current MySQL contents; keep the original knowledge base unchanged.")


if __name__ == "__main__":
    main()