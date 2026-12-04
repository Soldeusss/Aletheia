"""The purpose of evaluatePhase3.py is to run a resumable, quota-conscious paired
evaluation comparing Gemini baseline responses against RAG responses.
It has functionalities such as interleaving test categories, verifying experiment
configuration hashes, enforcing daily/run API limits, and saving each response
immediately so progress is not lost if an API error occurs.

No API calls by default:
    python evaluatePhase3.py

Explicitly allow up to 4 requests in this run and 8 counted attempts per PT day:
    python evaluatePhase3.py --execute --max-requests 4 --daily-cap 8
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import ragLogic as rag

# File paths used to store generated answers, API attempt logs, and experiment settings
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "phase3_results"
RESULTS_FILE = RESULTS_DIR / "answers.jsonl"       # Stores completed baseline and RAG responses
ATTEMPTS_FILE = RESULTS_DIR / "api_attempts.jsonl" # Tracks every API call attempt for daily quota enforcement
MANIFEST_FILE = RESULTS_DIR / "evaluation_config.json" # Locks experiment parameters so runs stay consistent


# The purpose of fingerprint() is to compute a SHA-256 hash of a file
# so we can verify that the test dataset and FAISS index have not changed mid-experiment.
def fingerprint(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        # Read the file in 1 MB chunks to avoid loading large files all at once into memory
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


# The purpose of read_jsonl() is to load previously saved JSONL records from disk
# so the evaluation can resume where it left off without repeating completed calls.
def read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# The purpose of append_jsonl() is to immediately write and flush a single JSON record
# to disk after each API step so progress is preserved if the script stops unexpectedly.
def append_jsonl(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.flush() # Force write to disk right away in case of a crash or 503 error


# The purpose of ordered_test_set() is to load the held-out evaluation tickets
# and interleave them across categories (Change, Incident, Problem, Request)
# so small daily batches test all four ticket types evenly.
def ordered_test_set():
    test = pd.read_csv(BASE_DIR / "100_test_tickets.csv", keep_default_na=False)
    if test.empty or test.ticket_id.duplicated().any():
        raise ValueError("Evaluation set is empty or has duplicate ticket IDs.")
    # Group tickets by category and sort by ticket_id for deterministic ordering
    groups = [
        test[test["type"] == typ].sort_values("ticket_id").to_dict("records")
        for typ in sorted(test["type"].unique())
    ]
    rows = []
    # The idea of this loop is to pick one ticket from each category in round-robin order
    for i in range(max(map(len, groups))):
        for group in groups:
            if i < len(group):
                rows.append(group[i])
    return rows


# The purpose of config_manifest() is to snapshot the current model settings
# and file hashes so we can guarantee every paired comparison uses identical parameters.
def config_manifest():
    return {
        "model": rag.GENERATION_MODEL,
        "embedding_model": rag.EMBEDDING_MODEL,
        "prompt_version": rag.PROMPT_VERSION,
        "temperature": rag.TEMPERATURE,
        "top_k": rag.TOP_K,
        "evaluation_sha256": fingerprint(BASE_DIR / "100_test_tickets.csv"),
        "index_sha256": fingerprint(BASE_DIR / "helpdesk.index"),
    }


# The purpose of ensure_same_config() is to prevent mixing results from different
# models, prompts, datasets, or indexes within the same evaluation run.
def ensure_same_config(manifest):
    if MANIFEST_FILE.exists():
        existing = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        if existing != manifest:
            raise RuntimeError(
                "Evaluation settings/test split/index changed since the first call. "
                "Do NOT mix runs. Archive phase3_results, then start a NEW experiment."
            )
    else:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# The purpose of pt_date() is to convert a UTC timestamp to Pacific Time (PT),
# which matches Google AI Studio's daily quota reset schedule.
def pt_date(timestamp_utc):
    return datetime.fromisoformat(timestamp_utc).astimezone(
        ZoneInfo("America/Los_Angeles")
    ).date()


# The purpose of main() is to parse command-line flags, determine which baseline/RAG
# pairs still need responses, enforce rate limits and daily caps, and save results safely.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Actually call Gemini")
    parser.add_argument("--max-requests", type=int, default=4, help="Maximum calls this run (default 4)")
    parser.add_argument("--daily-cap", type=int, default=16, help="Daily API attempt guard (default 8)")
    parser.add_argument("--min-gap-seconds", type=float, default=16, help="Minimum time between script calls")
    args = parser.parse_args()
    if args.max_requests < 1 or args.daily_cap < 1 or args.min_gap_seconds < 0:
        parser.error("caps must be positive and min-gap-seconds nonnegative")

    # Load test set and check which (ticket_id, condition) pairs are already completed
    test_rows = ordered_test_set()
    completed_rows = read_jsonl(RESULTS_FILE)
    completed = {(int(r["ticket_id"]), r["condition"]) for r in completed_rows}
    if len(completed) != len(completed_rows):
        raise RuntimeError("Duplicate result keys found. Inspect answers.jsonl before proceeding.")
    total = len(test_rows) * 2 # Each ticket requires two calls: baseline and RAG
    pending = [(r, cond) for r in test_rows
               for cond in ("baseline", "rag")
               if (int(r["ticket_id"]), cond) not in completed]
    print(f"Model: {rag.GENERATION_MODEL}")
    print(f"Evaluation: {len(test_rows)} tickets, {total} planned answers")
    print(f"Saved: {len(completed)}, remaining: {len(pending)}")
    print("Responses are generated only with --execute.")
    if not args.execute or not pending:
        return

    manifest = config_manifest()
    ensure_same_config(manifest)
    calls = 0 # Tracks how many API requests have been made in this run

    # The idea of this loop is to process pending tickets one by one while respecting
    # per-run caps, daily PT caps, and minimum cooldown delays between requests.
    for row, condition in pending:
        now = datetime.now(timezone.utc)
        attempt_rows = read_jsonl(ATTEMPTS_FILE)
        used_today = sum(
            1 for a in attempt_rows if a["model"] == rag.GENERATION_MODEL
            and pt_date(a["timestamp_utc"]) == now.astimezone(
                ZoneInfo("America/Los_Angeles")
            ).date()
        )
        if calls >= args.max_requests or used_today >= args.daily_cap:
            print(f"Stopped: {calls} calls this run, {used_today} recorded attempts today (PT).")
            return
        # Wait if the last API call was made too recently to avoid triggering rate limits
        if attempt_rows:
            last_time = datetime.fromisoformat(attempt_rows[-1]["timestamp_utc"])
            gap = (now - last_time).total_seconds()
            if gap < args.min_gap_seconds:
                time.sleep(args.min_gap_seconds - gap)

        ticket_id = int(row["ticket_id"])
        print(f"Calling {rag.GENERATION_MODEL}: ticket {ticket_id} [{condition}]")
        # Log BEFORE calling API because failed calls may still count against quota
        timestamp = datetime.now(timezone.utc).isoformat()
        append_jsonl(ATTEMPTS_FILE, {
            "timestamp_utc": timestamp, "model": rag.GENERATION_MODEL,
            "ticket_id": ticket_id, "condition": condition,
        })
        calls += 1
        try:
            if condition == "baseline":
                # Baseline sends only the user's question without historical tickets
                answer = rag.generate_baseline_answer(row["body"])
                retrieved = []
            else:
                # RAG retrieves the top-k similar tickets from FAISS/MySQL first
                matches = rag.retrieve_context(row["body"], top_k=rag.TOP_K)
                answer = rag._generate(rag.build_prompt(row["body"], matches))
                retrieved = [{"ticket_id": m["ticket_id"], "score": m["similarity"]}
                             for m in matches]
        except Exception as exc:
            # Stop immediately on API errors while keeping all previously saved responses
            print(f"Stopped after error ({type(exc).__name__}): {exc}")
            print("Previously completed answers remain saved.")

            if getattr(exc, "code", None) == 503:
                print("Gemini is overloaded. Try again later.")
            elif getattr(exc, "code", None) == 429:
                print("Rate limit or quota reached. Check Google AI Studio.")
            else:
                print("Check the error before rerunning.")

            return
        append_jsonl(RESULTS_FILE, {
            "timestamp_utc": timestamp,
            "ticket_id": ticket_id,
            "type": row["type"],
            "condition": condition,
            "model": rag.GENERATION_MODEL,
            "response": answer,
            "retrieved": retrieved,
        })
        print("  Saved.")
    print(f"Run complete: {calls} API calls recorded.")


if __name__ == "__main__":
    main()