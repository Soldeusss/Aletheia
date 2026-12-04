# Aletheia – AI Help Desk Assistant

## Project Overview

Aletheia is an AI help desk assistant that uses retrieval-augmented generation (RAG) to answer support questions using past support tickets.

The goal of this project was to determine whether giving Gemini relevant information from a company's support history could improve its answers compared to using Gemini on its own.

This project was developed as a semester project for COSC-645.

## Technologies Used

- **Python** – Main programming language
- **Pandas and NumPy** – Data cleaning and processing
- **MySQL** – Storage of historical support tickets
- **MiniLM** – Converts text into numerical vectors
- **FAISS** – Finds similar support tickets
- **Google Gemini** – Generates support responses
- **Streamlit** – Web interface and analytical dashboard

## Dataset

The project uses the [Customer IT Support Ticket Dataset](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets) by Tobias Bueck, available through Kaggle.

After cleaning and filtering the dataset for English-language tickets:

- Total cleaned tickets: 16,335
- Knowledge base: 16,135 tickets
- Reserved evaluation tickets: 200

The dataset contains four ticket categories: Incident, Request, Problem, and Change.

## Project Phases

### Phase 1 – Data Preparation

Cleaned the original dataset, assigned unique ticket IDs, and separated the evaluation tickets from the knowledge base.

### Phase 2 – Database and Search Infrastructure

Created a MySQL database to store historical support tickets and used MiniLM and FAISS to allow the system to search for similar questions.

### Phase 3 – RAG Implementation and Evaluation

Connected the retrieval system to Gemini and compared two approaches:

- **Baseline:** Gemini answers without historical support tickets.
- **RAG:** Gemini answers using the three most similar historical support tickets.

The responses were evaluated based on correctness and unsupported claims using AI-assisted, human-reviewed scoring.

### Phase 4 – Streamlit Dashboard

Developed a simple analytical dashboard that displays evaluation results, ticket distributions, correctness scores, and individual response comparisons.

The dashboard can display previously saved results without making additional Gemini API requests.

## Evaluation Results

Due to Gemini's daily API limits and recurring server overload issues, 29 of the planned 200 ticket comparisons were completed.

| Metric | Baseline | RAG |
|---|---:|---:|
| Average correctness (out of 2) | 1.862 | 1.931 |
| Responses with higher correctness | 1 | 3 |
| Tied comparisons | 25 | 25 |
| Unsupported-claim frequency | 51.7% | 62.1% |

RAG provided a small improvement in correctness but also introduced more unsupported claims.

The results suggest that additional historical information does not necessarily guarantee a better or more reliable response. RAG appeared particularly useful for questions involving organizational information, while Gemini alone performed well on most general troubleshooting questions.

## Core Files

| File | Description |
|---|---|
| cleanCSV.py | Cleans and separates the dataset |
| helpdeskIndex.py | Creates the MySQL database table and FAISS index |
| ragLogic.py | Handles ticket retrieval and Gemini responses |
| evaluatePhase3.py | Collects baseline and RAG responses |
| reviewPhase3.py | Exports evaluation records and calculates results |
| exportEvidence.py | Exports the historical tickets used during evaluation |
| app.py | Runs the Streamlit interface and dashboard |

The phase3_results folder contains the saved responses, reviewed scores, retrieved evidence, and experiment settings.

## Running the Project

### Install Dependencies

Create and activate a Python virtual environment, then install the required packages from the repository root:

```bash
python -m pip install -r requirements.txt
```

Navigate to the Core Files directory:

```bash
cd "Core Files"
```

### View the Evaluation Results

```bash
python reviewPhase3.py --summary
```

### Launch the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

The dashboard uses saved evaluation results and does not require a Gemini API key or MySQL connection for viewing those results.

### Full System Setup

To run the complete retrieval and generation system, MySQL, the original dataset, MiniLM, and a Gemini API key are required.

Create a local .env file using .env.example as a template and configure the database credentials and Gemini API key. Create the helpdesk_db database in MySQL.

The dataset and search index can be prepared using:

```bash
python cleanCSV.py
python helpdeskIndex.py --all
```

Test local retrieval without making a Gemini API request:

```bash
python ragLogic.py --query "My office Wi-Fi keeps disconnecting"
```

The evaluation program requires explicit permission through the --execute argument before making Gemini API requests.

The original saved results should be preserved when rebuilding the system or starting a new experiment.

## Project Limitations

- Gemini's API availability limited the evaluation sample.
- Some historical tickets contained acknowledgments rather than actual solutions.
- Some tickets were nearly identical to one another.
- The dataset included marketing and business inquiries outside traditional IT support.
- Evaluation scores were based on subjective judgments.

## Future Improvements

- Conduct a larger evaluation.
- Remove unrelated and duplicate tickets.
- Improve the quality of retrieved information.
- Reduce unsupported claims in generated responses.
- Integrate the system with an actual help desk ticket management system.

## What I Learned

This project provided practical experience with data preparation, database integration, semantic search, API integration, and AI evaluation.

It also helped me understand the importance of data quality, reliable system design, and testing whether a technology produces the expected results rather than simply assuming that it does.
