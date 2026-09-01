# Phase 1: Repository Analysis & Big Picture Overview

In this phase, we establish what the Industry-Aware Semantic Column Classifier project is, what problem it solves, who uses it, and how all the core parts connect at a high level.

---

## 1. What Problem Does This Project Solve?
Imagine an enterprise company that ingests thousands of raw datasets daily from different suppliers, departments, or systems. 
* One supplier labels a customer identification column as `cust_id`.
* Another labels it as `CustomerId`.
* A third labels it as `CLIENT_REF`.
* A healthcare hospital might label it as `patientid` or `pt_id`.

For a central data platform, this variation is a nightmare. It prevents automated reports, breaks table joins, and makes querying data difficult.

Our project solves this by automatically doing two things:
1. **Semantic Column Mapping**: Standardizing raw column headers (e.g., `cust_id` or `txn_val_inr`) into standardized semantic database terms (e.g., `customer_id` or `transaction_amount`).
2. **Industry Domain Detection**: Auto-detecting which industry domain the dataset belongs to (**Banking**, **Healthcare**, **Insurance**, or **Petroleum**) by voting on the standardized columns.

### Real-World Analogy
Think of this project as a **multilingual translator for data tables**. Instead of translating French or Spanish to English, it translates messy developer jargon (`txn_amt`, `pt_diag_cd`) into clean corporate standards (`transaction_amount`, `diagnosis`) and instantly categorizes the document type (e.g., "This is a Healthcare document").

---

## 2. Who Are the Users?
* **Data Engineers & Architects**: Who need to automatically register and catalog incoming datasets into a centralized data warehouse/lakehouse without manual work.
* **Data Governance Officers**: Who need to ensure data compliance and standard schema enforcement across the enterprise.
* **Data Analysts & Scientists**: Who need to find and merge similar features (like "income" or "billing") across different files and databases easily.

---

## 3. High-Level System Architecture & Flow
Here is the exact flow of data through the system:

```text
       [ Raw Input Columns ]
                 │
                 ▼
 ┌───────────────────────────────┐
 │ 1. Lexical Normalization      │  <-- Expands abbreviations (txn -> transaction)
 └───────────────────────────────┘
                 │
                 ▼
 ┌───────────────────────────────┐
 │ 2. Heuristic Direct Match     │  <-- Checks lookup tables for exact or token matches
 └───────────────────────────────┘
           │           │
           │(Match)    │(No Match)
           │           ▼
           │     ┌───────────────────────────────┐
           │     │ 3. SequenceMatcher (difflib)  │  <-- Compares string similarity (> 0.7)
           │     └───────────────────────────────┘
           │       │           │
           │       │(Match)    │(No Match)
           │       │           ▼
           │       │     ┌───────────────────────────────┐
           │       │     │ 4. SBERT Embedding similarity │  <-- Vector Cosine Similarity (> 0.6)
           │       │     └───────────────────────────────┘
           │       │       │           │
           │       │       │(Match)    │(No Match / Fallback)
           ▼       ▼       ▼           ▼
 ┌───────────────────────────┐   ┌───────────────────────────┐
 │ Standardized Label Found  │   │ 5. Local LLM (Phi-3)      │  <-- Resolves cryptic column names
 └───────────────────────────┘   └───────────────────────────┘
                 │                       │
                 └───────────┬───────────┘
                             │
                             ▼
               ┌───────────────────────────┐
               │ 6. Industry Voting Engine │
               └───────────────────────────┘
                             │
                             ▼
              ┌─────────────────────────────┐
              │ 7. Conflict Resolver /      │  <-- Forces "Insurance" over "Healthcare"
              │    LLM Industry Tie-Breaker │      if policy indicator exists; calls
              └─────────────────────────────┘      LLM if vote is tied.
                             │
                             ▼
                 [ Mappings & Industry ]
```

---

## 4. The Core Components
Our project uses a **two-tiered hybrid architecture** that balances speed, efficiency, and intelligence:
* **Lexical Normalizer**: Normalizes case, removes special characters, and maps common short abbreviations (like `txn` to `transaction` and `bal` to `balance`).
* **Direct Matcher**: Instantly resolves known headers using a static, compiled lookup table.
* **Semantic Embedding Matcher (SBERT)**: Runs a local Sentence-BERT model (`all-MiniLM-L6-v2`) to perform vector cosine similarity searches when spelling variations occur.
* **LLM Reasoning Agent (Ollama + Phi-3)**: Handles cryptic, out-of-vocabulary terms by sending micro-batches to a local lightweight Large Language Model.
* **Voting Engine & Conflict Resolver**: Aggregates the standardized columns to determine if a dataset is Banking, Insurance, Healthcare, or Petroleum. It includes specialized override rules (e.g. distinguishing a medical insurance dataset from clinical records) and calls the LLM as a tie-breaker if necessary.

---

## 5. Technology Stack & Rationale
Here is the technology stack used in this project, which you can defend in an interview:

1. **Python**: The default language for data engineering and machine learning, offering libraries like `scikit-learn` and `sentence-transformers`.
2. **Streamlit**: Used to build the web dashboard. *Rationale*: Allows rapid development of interactive web apps in pure Python, bypassing complex React/Node.js setups.
3. **Sentence-Transformers (SBERT - `all-MiniLM-L6-v2`)**: Used for semantic column matching. *Rationale*: Lightweight (80MB), fast, runs 100% locally on CPU/GPU, and returns high-quality semantic similarity vectors.
4. **Ollama & Phi-3**: A local runner hosting Microsoft's lightweight Phi-3 LLM. *Rationale*: Ensures enterprise data privacy (runs entirely locally, zero API costs) while providing reasoning capabilities for highly nested or obscure abbreviations.
5. **Pandas**: Used for CSV reading and tabular manipulation in the Streamlit UI.
6. **SequenceMatcher (`difflib`)**: Standard Python library used for fast string comparison before resorting to slow neural network models.

---

## 6. Interview Q&A Cheatsheet
* **The "Elevator Pitch"**: *"I built an enterprise metadata classification system that standardizes raw database columns into clean, canonical semantic labels and auto-detects their industry domains. It uses a hybrid architecture combining fast heuristics, local sentence embeddings (SBERT), and a local LLM (Ollama/Phi-3) to balance speed and reasoning capabilities."*
* **Design Rationale**: If asked why you used SBERT and heuristics instead of just sending everything to the LLM, explain: *"LLM calls are slow, expensive, and can timeout. By putting lexical normalizers, sequence matchers, and fast local SBERT embeddings first, we resolve 90%+ of columns in milliseconds. We only fallback to the LLM for highly cryptic columns that require conceptual reasoning."*

---

## 7. Study Assessment Questions
Please answer these questions to verify your understanding before moving to Phase 2:
1. In your own words, what is the core business problem this project solves?
2. Why is our architecture described as "hybrid"? What are the main components of this hybrid system?
3. What happens if a raw column header like `txn_val_inr` enters the system? Walk through the high-level steps of how it gets resolved.
4. Why did we choose to run SBERT and LLMs (Ollama) locally instead of using cloud APIs like OpenAI's GPT-4? What is the enterprise/interview-ready justification for this?
5. What is the purpose of the "Conflict Resolver" or "Override" in the voting engine (specifically regarding Healthcare and Insurance)?
