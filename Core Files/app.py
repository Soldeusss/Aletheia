"""The purpose of app.py is to provide the Streamlit web interface and analytical
dashboard for Aletheia.
It has functionalities such as running live semantic retrieval or Gemini queries,
displaying evaluation summary metrics and charts, comparing baseline vs. RAG answers
side by side, and plotting a 2D PCA projection of stored embeddings.
"""
import os
from pathlib import Path

# Force Hugging Face to use locally cached MiniLM files so startup does not hang on network checks
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pandas as pd
import streamlit as st

# Paths and column names used to read local evaluation results
BASE = Path(__file__).resolve().parent
RESULTS = BASE / "phase3_results"
SCORE_COLUMNS = ["baseline_correctness_0to2", "rag_correctness_0to2",
                 "baseline_unsupported_0or1", "rag_unsupported_0or1"]

st.set_page_config(page_title="Aletheia", page_icon="🔎", layout="wide")
st.title("Aletheia")
st.caption("IT help desk · Semantic retrieval and Gemini comparison")


# The purpose of read_review() is to load the locally scored human_review.csv file
# without making any external API requests.
def read_review():
    """Read only the review sheet generated and scored locally."""
    actual = RESULTS / "human_review.csv"
    if not actual.exists():
        return None, "No local review CSV found. Run reviewPhase3.py --export."
    return pd.read_csv(actual), "Locally saved responses and reviewer-entered scores."


# The purpose of show_record() is to render a collapsible expander containing
# a historical ticket's original question and past support response.
def show_record(record, title):
    with st.expander(title):
        st.markdown("**Original ticket**")
        st.write(str(record.get("body", "")).replace("\\n", "\n"))
        st.markdown("**Historical response**")
        st.write(str(record.get("answer", "")).replace("\\n", "\n"))


# Split the interface into a live help desk test tab and a saved evaluation analytics tab
live, saved = st.tabs(["Help desk", "Saved evaluation & analytics"])

with live:
    st.subheader("Ask a question")
    st.caption("Local retrieval uses no Gemini quota. Generating an answer attempts one API call; the SDK may retry.")
    with st.form("helpdesk"):
        question = st.text_area("Support question", height=110,
                                placeholder="My office Wi-Fi keeps disconnecting.")
        mode = st.radio("Mode", ["Local retrieval only (no API)", "RAG answer", "Baseline answer"], index=0)
        run = st.form_submit_button("Submit")
    if run:
        st.session_state.pop("helpdesk_result", None)
        if not question.strip():
            st.warning("Enter a support question first.")
        else:
            try:
                import ragLogic as rag
                matches = []
                answer = None
                # Retrieve similar tickets first unless running in Baseline-only mode
                if mode != "Baseline answer":
                    with st.spinner("Searching local support tickets..."):
                        matches = rag.retrieve_context(question.strip(), top_k=rag.TOP_K)
                # Save retrieved tickets in session state before calling Gemini in case the API fails
                st.session_state["helpdesk_result"] = (question, mode, matches, None)
                if mode != "Local retrieval only (no API)":
                    with st.spinner("Generating answer with Gemini..."):
                        prompt = rag.build_prompt(question.strip(), matches if mode == "RAG answer" else None)
                        answer = rag._generate(prompt)
                st.session_state["helpdesk_result"] = (question, mode, matches, answer)
            except Exception as exc:
                # Avoid printing raw exception details so database credentials are never exposed in the UI
                st.error(f"Request failed ({type(exc).__name__}). Check MySQL, local model files, FAISS index, or Gemini availability. Saved evaluation remains available.")
    result = st.session_state.get("helpdesk_result")
    if result:
        q, selected_mode, matches, answer = result
        st.markdown("**Question:** " + q)
        if answer is not None:
            st.subheader(selected_mode)
            st.markdown(answer)
        if selected_mode != "Baseline answer":
            st.subheader("Retrieved tickets")
            if not matches:
                st.info("No matching records returned.")
            for rank, m in enumerate(matches, 1):
                show_record(m, f"{rank}. Ticket {m['ticket_id']} — cosine {m['similarity']:.3f} — {m['subject']}")

with saved:
    st.subheader("Saved baseline/RAG comparisons")
    data, status = read_review()
    if data is None or data.empty:
        st.info("Run python reviewPhase3.py --export to create phase3_results/human_review.csv.")
    else:
        st.caption(status + " This tab does not contact Gemini or Hugging Face.")
        st.metric("Complete ticket pairs", len(data))
        st.bar_chart(data["type"].value_counts().rename("Tickets"))
        if all(c in data.columns for c in SCORE_COLUMNS):
            scored = data.copy()
            scored[SCORE_COLUMNS] = scored[SCORE_COLUMNS].apply(pd.to_numeric, errors="coerce")
            scored = scored.dropna(subset=SCORE_COLUMNS)
            # Validate rubric values before calculating average metrics
            valid = scored[SCORE_COLUMNS[0]].isin([0,1,2]) & scored[SCORE_COLUMNS[1]].isin([0,1,2]) & scored[SCORE_COLUMNS[2]].isin([0,1]) & scored[SCORE_COLUMNS[3]].isin([0,1])
            if not valid.all():
                st.warning("Invalid rubric values found. Correct them in human_review.csv before using the results.")
            scored = scored[valid]
            if len(scored) != len(data):
                st.info(f"{len(scored)} of {len(data)} pairs have complete, valid scores. Metrics use only those pairs.")
            if not scored.empty:
                b, r = scored[SCORE_COLUMNS[0]], scored[SCORE_COLUMNS[1]]
                c1,c2,c3 = st.columns(3)
                c1.metric("Baseline mean (0–2)", f"{b.mean():.3f}")
                c2.metric("RAG mean (0–2)", f"{r.mean():.3f}")
                c3.metric("Scored pairs", len(scored))
                st.write(f"RAG better: {(r>b).sum()} | Ties: {(r==b).sum()} | Baseline better: {(r<b).sum()}")
                st.write(f"Unsupported-claim flags: baseline {scored[SCORE_COLUMNS[2]].sum():.0f}/{len(scored)}, RAG {scored[SCORE_COLUMNS[3]].sum():.0f}/{len(scored)}")
                st.markdown("**Correctness by ticket type**")
                st.bar_chart(scored.groupby("type")[[SCORE_COLUMNS[0],SCORE_COLUMNS[1]]].mean().rename(columns={SCORE_COLUMNS[0]:"Baseline",SCORE_COLUMNS[1]:"RAG"}), stack = False)
                if "purpose" in scored.columns:
                    st.markdown("**Correctness by request purpose**")
                    st.bar_chart(scored.groupby("purpose")[[SCORE_COLUMNS[0],SCORE_COLUMNS[1]]].mean().rename(columns={SCORE_COLUMNS[0]:"Baseline",SCORE_COLUMNS[1]:"RAG"}))
        st.divider()
        # Allow inspecting any individual evaluation ticket with Baseline and RAG answers side by side
        tid = st.selectbox("Select a saved ticket", data["ticket_id"].tolist())
        row = data.loc[data.ticket_id == tid].iloc[0]
        st.markdown(f"**Ticket #{tid} · {row['type']}**")
        st.write(row["question"].replace("\\n", "\n"))
        left,right = st.columns(2)
        with left:
            st.markdown("### Baseline")
            st.markdown(row["baseline_answer"])
        with right:
            st.markdown("### RAG")
            st.markdown(row["rag_answer"])
        with st.expander("Historical reference answer"):
            st.write(row["reference_answer"].replace("\\n", "\n"))
        st.caption(f"Retrieved ticket IDs: {row['retrieved_ticket_ids']}")
        evidence = RESULTS / "retrieved_evidence.csv"
        if evidence.exists():
            records = pd.read_csv(evidence).query("evaluation_ticket_id == @tid").sort_values("rank")
            for _, rec in records.iterrows():
                show_record(rec, f"Retrieved ticket {rec['retrieved_ticket_id']} — rank {rec['rank']}")
        else:
            st.caption("Run python exportEvidence.py to export historical records from MySQL.")
        if "notes" in row.index and pd.notna(row["notes"]):
            with st.expander("Review notes"):
                st.write(row["notes"])
    st.divider()
    st.markdown("**Optional: semantic embedding visualization**")
    st.caption("A two-dimensional PCA projection of 100 stored vectors (25 per ticket type). Exploratory only; it does not establish actual clusters. No Gemini requests.")
    if st.button("Plot stored embeddings"):
        try:
            import numpy as np
            import faiss
            from sklearn.decomposition import PCA
            import ragLogic as rag
            with st.spinner("Reading stored embeddings..."):
                # Sample 25 tickets per category and reduce their 384D vectors to 2D using PCA
                kb = pd.read_csv(BASE / "knowledge_base_tickets.csv")
                sample = kb.groupby("type", group_keys=False).sample(n=25, random_state=42)
                index = rag.vector_index()
                vectors = np.vstack([index.reconstruct(int(t)) for t in sample.ticket_id])
                xy = PCA(n_components=2).fit_transform(vectors)
                plot = pd.DataFrame({"PC1":xy[:,0], "PC2":xy[:,1], "Ticket type":sample.type.to_numpy()})
            st.scatter_chart(plot, x="PC1", y="PC2", color="Ticket type")
        except Exception as exc:
            st.warning(f"Embedding visualization unavailable ({type(exc).__name__}). Verify the local knowledge-base CSV and FAISS ID index. The saved comparison still works.")