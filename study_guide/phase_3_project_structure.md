# Phase 3: Project Structure & File Roles

In this phase, we analyze the repository's directory layout, detail the responsibilities of each file, map the dependencies between components, and explain why this layout is suited for an enterprise environment.

---

## 1. Repository Layout Tree
Here is the folder structure of your workspace:

```text
Enterprise-Semantic-Data-Classifier/
├── data/
│   └── columns_data.json         # Curated raw schemas with industry labels
├── notebooks/
│   └── PBL_6_th.ipynb            # Prototyping, similarity trials, and keyword research
├── scripts/
│   └── fetch_new_data.py         # Kaggle API schema collector
├── tests/
│   ├── test_cases.json           # 200 evaluation test cases (Base & Chaos)
│   └── run_tests.py              # CLI test suite with caching & LLM mocking
├── app.py                        # Streamlit web interface
├── classifier_core.py            # Core hybrid pipeline and similarity logic
├── column_classifier.py          # Standalone CLI batch classifier tool
├── requirements.txt              # Dependency file
└── .gitignore                    # Standard file exclusions
```

---

## 2. In-Depth File & Folder Responsibilities

### `classifier_core.py`
* **Type**: Core Business Logic / Library.
* **Role**: Houses the central matching dictionaries (`final_groups`, `abbreviation_map`, `semantic_map`), the SBERT loader (`load_sbert_model()`), the Ollama LLM batch caller (`classify_columns_llm_batch()`), the column match waterfall (`classify_column()`), and the industry voting engine.
* **Who uses it?**: Imported by `app.py` (web interface) and `tests/run_tests.py` (evaluation suite).
* **If removed**: The entire classification pipeline breaks. The UI and tests will fail to run because the matching intelligence is gone.

### `app.py`
* **Type**: Frontend / Presentation Layer.
* **Role**: Implements the Streamlit-based web dashboard. It allows users to paste comma-separated headers manually or upload a CSV file to parse the header row. It presents the output as clean dataframes and custom CSS badges.
* **Who uses it?**: End users, data analysts, or system administrators performing manual schema classification.
* **If removed**: The interactive web interface is lost. Users would have to run evaluations strictly via the CLI tool.

### `column_classifier.py`
* **Type**: CLI Interface.
* **Role**: A standalone CLI script that reads datasets from an input JSON (defaults to `data/columns_data.json`), queries the local Ollama LLM, applies fallback mappings from its internal dictionary, and writes predictions to `classified_output.json`.
* **Who uses it?**: Data engineers running batch schema cataloging in terminal environments or scheduled cron jobs.
* **If removed**: Automated batch classification via the command line becomes unavailable.

### `data/columns_data.json`
* **Type**: Data Layer (Database Mock).
* **Role**: Contains metadata records for datasets scraped from Kaggle, mapping dataset repository names to their ground-truth industry domains and raw columns.
* **Who uses it?**: Read by `column_classifier.py` and `scripts/fetch_new_data.py` (which appends new records).
* **If removed**: The CLI tool `column_classifier.py` will fail to run because it cannot find its input dataset catalog.

### `tests/` (Evaluation Layer)
* **`test_cases.json`**: Contains 200 validation tests split into baseline standard names (easy) and abbreviation chaos names (tough).
* **`run_tests.py`**: Runs tests across the pipeline. It parses command-line arguments to test different tiers (`--fast` for heuristics + SBERT baseline, `--with-llm` for the full hybrid pipeline, `--compare` to print a side-by-side metric comparison, and `--cache` to pre-build LLM calls).
* **If removed**: We lose our test suite, making it impossible to run regression testing or quantitatively measure accuracy improvements.

### `scripts/fetch_new_data.py`
* **Type**: Ingestion Script / Utility.
* **Role**: Automates data collection. It calls the Kaggle API CLI, downloads specified dataset zips, extracts them, reads the headers of tables (`.csv`, `.txt`, `.data`), filters out meaningless headers (like `unnamed`), and appends the new schemas to `data/columns_data.json`.
* **Who uses it?**: Developers expanding the data catalog.
* **If removed**: Developers must manually download Kaggle datasets and write schema JSON structures by hand.

### `requirements.txt`
* **Type**: Dependency Manifest.
* **Role**: Declares external package versions (like `sentence-transformers` for embeddings, `streamlit` for UI, and `scikit-learn` for cosine similarity calculations).
* **If removed**: Installing the correct versions of packages across environments becomes error-prone, leading to installation crashes.

---

## 3. Dependency Relationships
Below is the relationship diagram representing how components import and depend on each other:

```
                  ┌──────────────┐
                  │ Requirements │
                  └──────┬───────┘
                         │
                         ▼
┌──────────────┐  ┌──────────────┐  ┌────────────────┐
│   Tests      │  │  Streamlit   │  │ CLI Batch Tool │
│ (run_tests)  │  │   (app.py)   │  │(col_classifier)│
└──────┬───────┘  └──────┬───────┘  └────────┬───────┘
       │                 │                   │
       ▼                 ▼                   │
┌────────────────────────────────┐           │
│           Core Logic           │           │
│      (classifier_core.py)      │           │
└──────────────┬─────────────────┘           │
               │                             │
               ▼                             ▼
       ┌──────────────┐              ┌───────────────┐
       │ Local Models │              │  Input Data   │
       │(SBERT / LLM) │              │(columns_data) │
       └──────────────┘              └───────────────┘
```

---

## 4. Key Architectural Design Decisions
If asked in an interview: *"Why is the project structured this way?"*

1. **Separation of Presentation and Logic**: We kept all machine learning code, embeddings, and prompt generation in `classifier_core.py`, while leaving `app.py` purely focused on rendering inputs and tables. This allows us to modify the web design or change Streamlit to FastAPI/React without rewriting any similarity or AI algorithms.
2. **Encapsulated Test Suite**: Placing both easy and chaos test cases in `tests/test_cases.json` away from the source code ensures we can evaluate different pipeline versions (Heuristics-only, SBERT-only, Hybrid SBERT+LLM) against the exact same baseline benchmark.
3. **Decoupled CLI Tool**: The standalone tool `column_classifier.py` is decoupled from SBERT and Streamlit dependencies, allowing it to run as a fast script using raw request payloads to Ollama, suitable for minimal terminal containers.

---

## 5. Interview Q&A Cheatsheet
* **Question**: *What is the relationship between `classifier_core.py` and `app.py`?*
* **Answer**: *"We decoupled the logic layer from the presentation layer. `classifier_core.py` functions as our business logic engine, managing model loadings, vector similarity matching, and LLM integrations. `app.py` acts strictly as our frontend presentation client, capturing input events and sending them to `process_columns()` in the core engine."*
* **Question**: *If you wanted to replace Streamlit with a production React web app, which files would need to change?*
* **Answer**: *"We would replace `app.py` with a web framework like FastAPI to expose our core logic as a REST API endpoint. We would not have to modify `classifier_core.py` or the SBERT/LLM processing modules, because the core logic is completely decoupled from the UI framework."*

---

## 6. Study Assessment Questions
Please answer the following questions to lock in your understanding of the structure:
1. What is the role of `classifier_core.py` in the workspace, and which files import it?
2. Why is the CLI tool (`column_classifier.py`) decoupled from the Streamlit app? What business value does this separation provide?
3. What is the purpose of `scripts/fetch_new_data.py`, and how does it obtain metadata?
4. If you removed `requirements.txt` from this project, what problems would a new developer face when setting up the repository?
5. How are the test cases in `tests/test_cases.json` structured, and why do we separate them from the main codebase?
