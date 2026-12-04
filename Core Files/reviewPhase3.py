"""The purpose of reviewPhase3.py is to export completed baseline/RAG response pairs
for human evaluation and calculate summary statistics once scoring is finished.
It has functionalities such as pairing baseline and RAG responses into a CSV sheet,
preserving existing manual scores on re-export, and computing mean correctness and
unsupported-claim rates.

    python reviewPhase3.py --export
    # Fill in columns in phase3_results/human_review.csv using Excel/Sheets
    python reviewPhase3.py --summary

Scores: correctness 0=incorrect, 1=partial, 2=correct;
unsupported 0=no clear unsupported claim, 1=unsupported claim present.
Manual scores are judgments, not objective ground-truth accuracy.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# File paths for saved evaluation responses and the human review spreadsheet
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "phase3_results"
ANSWERS = RESULTS_DIR / "answers.jsonl"
REVIEW = RESULTS_DIR / "human_review.csv"


# The purpose of read_answers() is to load all saved model responses from answers.jsonl
# into a pandas DataFrame for easy filtering and pairing.
def read_answers():
    if not ANSWERS.exists():
        return pd.DataFrame()
    records = [json.loads(line) for line in ANSWERS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(records)


# The purpose of export() is to match completed baseline and RAG responses by ticket_id
# and export them into human_review.csv without overwriting any scores already entered.
def export():
    data = read_answers()
    if data.empty:
        print("No generated responses yet. Run the evaluation first.")
        return
    test = pd.read_csv(BASE_DIR / "100_test_tickets.csv", keep_default_na=False)
    out = []
    # The idea of this loop is to build one side-by-side comparison row per completed ticket
    for _, ticket in test.iterrows():
        entries = data.loc[data.ticket_id == ticket.ticket_id]
        conditions = {r["condition"]: r for _, r in entries.iterrows()}
        # Skip tickets that only have one condition completed so far
        if "baseline" not in conditions or "rag" not in conditions:
            continue  # export completed PAIRS only
        rag_row = conditions["rag"]
        out.append({
            "ticket_id": int(ticket.ticket_id),
            "type": ticket.type,
            "question": ticket.body,
            "reference_answer": ticket.answer,
            "baseline_answer": conditions["baseline"]["response"],
            "rag_answer": rag_row["response"],
            "retrieved_ticket_ids": ",".join(str(m["ticket_id"]) for m in rag_row["retrieved"]),
            "baseline_correctness_0to2": "",
            "rag_correctness_0to2": "",
            "baseline_unsupported_0or1": "",
            "rag_unsupported_0or1": "",
            "notes": "",
        })
    if not out:
        print("No completed baseline/RAG pairs yet.")
        return
    fresh = pd.DataFrame(out)
    # If human_review.csv already exists, keep previously scored rows and append only new pairs
    if REVIEW.exists():
        existing = pd.read_csv(REVIEW, keep_default_na=False)
        added = fresh.loc[~fresh.ticket_id.isin(existing.ticket_id)]
        combined = pd.concat([existing, added], ignore_index=True)
        print(f"Preserved {len(existing)} existing review rows; added {len(added)} new pairs.")
    else:
        combined = fresh
        print(f"Exported {len(fresh)} paired reviews.")
    combined.to_csv(REVIEW, index=False)
    print(f"Review sheet: {REVIEW}")


# The purpose of summary() is to validate the manual rubric scores in human_review.csv
# and print mean correctness, win/tie/loss counts, and unsupported-claim frequencies.
def summary():
    if not REVIEW.exists():
        print("Review sheet missing. Run --export first.")
        return
    data = pd.read_csv(REVIEW)
    # Convert scoring columns to numeric so blank cells become NaN and can be filtered out
    for name in ["baseline_correctness_0to2", "rag_correctness_0to2",
                 "baseline_unsupported_0or1", "rag_unsupported_0or1"]:
        data[name] = pd.to_numeric(data[name], errors="coerce")
    scored = data.dropna(subset=[
        "baseline_correctness_0to2", "rag_correctness_0to2",
        "baseline_unsupported_0or1", "rag_unsupported_0or1",
    ]).copy()
    if scored.empty:
        print(f"There are {len(data)} paired answers, but no fully scored pairs yet.")
        return
    # Verify that every score strictly matches the allowed rubric values (0/1/2 and 0/1)
    valid = (
        scored.baseline_correctness_0to2.isin([0, 1, 2])
        & scored.rag_correctness_0to2.isin([0, 1, 2])
        & scored.baseline_unsupported_0or1.isin([0, 1])
        & scored.rag_unsupported_0or1.isin([0, 1])
    )
    if not valid.all():
        raise ValueError("Scoring columns must contain correctness 0/1/2 and unsupported 0/1.")
    b = scored.baseline_correctness_0to2
    r = scored.rag_correctness_0to2
    print(f"Fully reviewed pairs: {len(scored)} / {len(data)}")
    print(f"Mean correctness (0-2): baseline={b.mean():.3f}; RAG={r.mean():.3f}")
    print(f"RAG better={int((r>b).sum())}, tied={int((r==b).sum())}, baseline better={int((r<b).sum())}")
    print("Unsupported-claim frequency (human-rated): ")
    print(f"  baseline={scored.baseline_unsupported_0or1.mean():.1%}")
    print(f"  RAG={scored.rag_unsupported_0or1.mean():.1%}")
    print("These are subjective rubric scores; review the references and report limitations.")


# The purpose of main() is to parse whether the user wants to --export or --summary
# and run the corresponding review workflow.
def main():
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--export", action="store_true")
    task.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    export() if args.export else summary()


if __name__ == "__main__":
    main()