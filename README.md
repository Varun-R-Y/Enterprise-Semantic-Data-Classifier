# 🧠 Industry-Aware Semantic Column Classifier

An enterprise-ready metadata classification system that standardizes raw dataset column headers (e.g., `cust_id`, `txn_val_inr`, `pt_diag_cd`) into semantic terms (e.g., `customer_id`, `transaction_amount`, `diagnosis`) and auto-detects the overall industry domain (**Banking**, **Healthcare**, **Insurance**, or **Petroleum**).

This project implements a **two-tiered hybrid architecture** that balances performance and reasoning by combining lexical matchers and fast Sentence-BERT (SBERT) embeddings with local Large Language Models (Ollama / Phi-3).

---

## 📊 System Architecture

The following diagram illustrates how raw column headers are parsed, classified, and used to determine the dataset's domain:

```mermaid
graph TD
    A[Raw Input Columns] --> B[Lexical Normalization & Tokenizer]
    B --> C{Heuristic Matcher}
    C -->|Match Found| G[Assign Standardized Label]
    C -->|No Match| D{SBERT Cosine Similarity}
    D -->|Similarity > 0.6| G
    D -->|Similarity <= 0.6| E[Local LLM Sub-Batching]
    E --> G
    G --> H[Industry Keyword Voting]
    H --> I{Ambiguity or Tie?}
    I -->|Yes| J[Ollama Industry Tie-Breaker]
    I -->|No| K[Final Output: Mappings & Industry Domain]
    J --> K
```

---

## ✨ Features

- **Lexical Normalization**: Normalizes cases, maps abbreviations (`txn` $\rightarrow$ `transaction`, `acc` $\rightarrow$ `account`), and checks for direct target schemas.
- **SBERT Semantic Matching**: Leverages `all-MiniLM-L6-v2` embeddings locally to identify standard matches above a $0.6$ cosine similarity threshold.
- **Local LLM Fallback (Ollama/Phi-3)**: Handles cryptic, out-of-vocabulary, or highly nested industry abbreviations using local reasoning.
- **Sub-Batching Optimization**: Processes LLM queries in micro-batches of size 5 (or 20 for test evaluations) to avoid HTTP timeouts on standard consumer hardware.
- **LLM Tie-Breaker**: Performs direct dataset classification queries if keyword voting results in an industry domain tie.
- **Robustness Override**: Safely bypasses SBERT loading using `DISABLE_SBERT=1` to avoid C-level NumPy crashes on experimental OS/Python configurations.

---

## 📂 Project Organization

The repository has been structured cleanly to separate scripts, data, and tests:

```
├── data/
│   └── columns_data.json         # Curated datasets and metadata schemas
├── notebooks/
│   └── PBL_6_th.ipynb            # Jupyter analysis and model prototyping notebook
├── scripts/
│   └── fetch_new_data.py         # Utility script to scrape new dataset headers from Kaggle
├── tests/
│   ├── test_cases.json           # Unified 200 evaluation test cases (base + tough)
│   └── run_tests.py              # CLI test runner supporting SBERT, LLM, and caching
├── .gitignore                    # standard Git exclusions (caches, virtual env, output logs)
├── app.py                        # Streamlit web application dashboard
├── classifier_core.py            # Core pipeline and similarity classification library
├── column_classifier.py          # Standalone CLI batch classifier tool
├── requirements.txt              # Project package dependencies
└── research_paper_context.md     # Detailed summary and draft details for research papers
```

---

## ⚙️ Setup & Installation

### 1. Python Environment Setup
We recommend creating a Python virtual environment to manage dependencies:

```bash
# Clone the repository and navigate to root
cd IDT

# Initialize virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Windows (Cmd):
.venv\Scripts\activate.bat
# On macOS/Linux:
source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 2. Local LLM Setup (Ollama)
The hybrid pipeline relies on Ollama running locally:
1. Download and install [Ollama](https://ollama.com/).
2. Pull the default light-weight reasoning model (`phi3`):
   ```bash
   ollama pull phi3
   ```
3. Make sure Ollama is running (`ollama serve`) before executing LLM-based pipelines.

---

## 🚀 Usage Guide

### 1. Interactive Streamlit Dashboard
Launch the web interface to manually input columns or upload CSV datasets to run the classifier dynamically:

```bash
streamlit run app.py
```

### 2. Batch CLI Classifier
Run classification on dataset schemas stored in `data/columns_data.json` or custom JSON paths:

```bash
# Process default schemas with local Ollama checks
python column_classifier.py

# Process custom files with skip check and specified limits
python column_classifier.py --input data/columns_data.json --limit 5 --skip-check
```

---

## 🧪 Evaluation & Testing

The project contains a rigorous evaluation suite containing **200 test cases** (100 baseline standard schemas + 100 challenging chaos/abbreviation schemas) to measure accuracy.

### Run Fast Baseline Heuristics + SBERT (LLM Mocked)
```bash
python tests/run_tests.py --fast
```

### Run SBERT + Local LLM Pipeline
Make sure Ollama is running:
```bash
python tests/run_tests.py --with-llm
```

### Run Caching Optimized LLM Suite (Highly Recommended for Speed)
To avoid model generation timeouts on CPU/GPU, this fetches unique columns in compact formats first, caching results for instant validation:
```bash
python tests/run_tests.py --with-llm --cache
```

### Run Model Comparison (Baseline vs. SBERT+LLM)
Outputs side-by-side metrics:
```bash
python tests/run_tests.py --compare --cache
```

### Troubleshooting: NumPy C-Level Crashes on Python 3.13 (Windows)
If your system crashes on loading `sentence-transformers` due to experimental NumPy builds, you can easily bypass SBERT loading and run the fast heuristics fallback by appending the `--no-sbert` flag:
```bash
python tests/run_tests.py --fast --no-sbert
```

---


