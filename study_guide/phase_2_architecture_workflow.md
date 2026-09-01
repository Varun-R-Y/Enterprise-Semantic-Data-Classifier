# Phase 2: Project Architecture & Core Workflow

In this phase, we analyze the architectural flow of the system, trace the journey of data from raw inputs to final classification, and detail the integration of lexical matching, SBERT, and Local LLMs.

---

## 1. High-Level Architectural Pipeline
Our system uses a sequential, multi-tiered verification pipeline designed to minimize computational latency. 

```
                                  [ Raw Input Columns ]
                                            │
                                            ▼
                     ┌─────────────────────────────────────────────┐
                     │          Lexical Normalization              │
                     │          - case fold, strip punctuation     │
                     │          - expand abbreviations             │
                     └─────────────────────────────────────────────┘
                                            │
                                            ▼
                     ┌─────────────────────────────────────────────┐
                     │          Tier 1: Heuristic Matches          │
                     │          - Exact matching                   │
                     │          - Token-based keyword matching     │
                     └─────────────────────────────────────────────┘
                                       │         │
                               (Found) │         │ (Not Found)
                                       │         ▼
                                       │   ┌────────────────────────────────────────┐
                                       │   │ Tier 2: Sequence Matcher               │
                                       │   │ - difflib.SequenceMatcher ratio > 0.7  │
                                       │   └────────────────────────────────────────┘
                                       │     │         │
                                       │     │(Found)  │ (Not Found)
                                       │     │         ▼
                                       │     │   ┌──────────────────────────────────┐
                                       │     │   │ Tier 3: SBERT Vector Cosine Sim  │
                                       │     │   │ - all-MiniLM-L6-v2 sim > 0.6     │
                                       │     │   └──────────────────────────────────┘
                                       │     │     │         │
                                       │     │     │(Found)  │ (Not Found / Unknown)
                                       ▼     ▼     ▼         ▼
┌────────────────────────────────────────────────────────┐ ┌────────────────────────┐
│               Provisional Standard Term                │ │ Tier 4: Local LLM      │
│               (e.g., "transaction_amount")             │ │ - Phi-3 batch reasoning│
└────────────────────────────────────────────────────────┘ └────────────────────────┘
                           │                                     │
                           └──────────────────┬──────────────────┘
                                              │ (Merges & resolves final mappings)
                                              ▼
                               ┌─────────────────────────────┐
                               │   Industry Voting Engine    │
                               │   - Tallies keywords        │
                               └─────────────────────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │   Conflict Resolver         │
                               │   - Overrides HC -> Ins     │
                               │   - LLM Tie-Breaker fallback    │
                               └─────────────────────────────┘
                                              │
                                              ▼
                                 [ Mappings & Industry Result ]
```

---

## 2. Component Communication & API Contracts
The system consists of three main operational boundaries:
1. **The User Interface / Client (`app.py` or `column_classifier.py`)**: Receives the raw inputs, handles file ingestion, coordinates with the core processing library, and formats UI views.
2. **The Core Pipeline Engine (`classifier_core.py`)**: Executes lexical operations, SBERT calculations, and coordinates LLM invocations.
3. **The Local LLM Host (Ollama running `phi3`)**: Receives prompt payloads over local HTTP endpoints and responds with structured data.

### Communication Flow & Data Contracts
Below is the sequential diagram of the runtime execution of a single dataset classification request:

```
┌──────────────┐         ┌─────────────────────┐         ┌────────────────┐         ┌────────────┐
│ Client (UI)  │         │   classifier_core   │         │  SBERT Model   │         │ Local LLM  │
│  (Streamlit) │         │   (Pipeline Core)   │         │ (Transformers) │         │  (Ollama)  │
└──────┬───────┘         └──────────┬──────────┘         └───────┬────────┘         └─────┬──────┘
       │                            │                            │                        │
       │ process_columns(cols)      │                            │                        │
       ├───────────────────────────>│                            │                        │
       │                            │ load_sbert_model()         │                        │
       │                            ├───────────────────────────>│                        │
       │                            │ <── returns model & vectors│                        │
       │                            │<───────────────────────────┤                        │
       │                            │                            │                        │
       │                            │ classify_columns_llm_batch()                        │
       │                            ├────────────────────────────────────────────────────>│
       │                            │ <── returns batch predictions (JSON)                │
       │                            │<────────────────────────────────────────────────────┤
       │                            │                            │                        │
       │                            │ [For each raw column: ]    │                        │
       │                            │   - normalize()            │                        │
       │                            │   - heuristic lookup       │                        │
       │                            │   - SequenceMatcher        │                        │
       │                            │   - SBERT similarity check │                        │
       │                            │                            │                        │
       │                            │ [Resolve and merge maps]   │                        │
       │                            │ [Tally industry votes]     │                        │
       │                            │                            │                        │
       │                            │ (If voting tie or unknown) │                        │
       │                            │ classify_industry_llm_fallback()                    │
       │                            ├────────────────────────────────────────────────────>│
       │                            │ <── returns tie-breaker industry                    │
       │                            │<────────────────────────────────────────────────────┤
       │                            │                            │                        │
       │                            │ [Healthcare override check]│                        │
       │ <── returns (ind, maps, sc)│                            │                        │
       │<───────────────────────────┤                            │                        │
       │                            │                            │                        │
```

---

## 3. In-Depth Operational Step Breakdown

### Step 1: Lexical Normalization
* **Implementation**: `normalize(col)` in `classifier_core.py`
* **Input**: A raw string (`"txn_val_inr"`).
* **Process**: 
  1. Convert to lowercase: `"txn_val_inr"`.
  2. Replace non-alphanumeric characters with underscores: `txn_val_inr` (no change).
  3. Collapse double underscores, strip leading/trailing underscores.
  4. Tokenize by splitting on `_`: `["txn", "val", "inr"]`.
  5. Check tokens against `abbreviation_map` (e.g., `"txn"` -> `"transaction"`).
  6. Join tokens back: `"transaction_val_inr"`.
* **Output**: A normalized string (`"transaction_val_inr"`).

### Step 2: Tier 1 & 2 Heuristic Lookup
* **Implementation**: `classify_column(col, model, known_embeddings)` in `classifier_core.py`
* **Input**: Normalized string.
* **Process**:
  * **Direct Match**: Looks up normalized string in `final_groups` mapping.
  * **Token Shortcut**: Splits word on `_` and checks individual tokens. If any token matches a synonym in `semantic_map` (e.g. `amount` -> `transaction_amount`), it standardizes immediately.
  * **SequenceMatcher**: Runs `difflib.SequenceMatcher(None, col_norm, key)` against all known keys in `final_groups`. If the character overlap score ratio is greater than `0.7`, the match is returned.
* **Output**: A standardized column string or `"unknown"`.

### Step 3: Tier 3 SBERT Embeddings Matcher
* **Implementation**: `load_sbert_model()` and `classify_column()`
* **Input**: Normalized column header.
* **Process**:
  1. Generate a high-dimensional vector representation of the column header via local sentence-transformers using the `all-MiniLM-L6-v2` model.
  2. Perform a cosine similarity calculation against pre-computed embeddings of all known canonical names.
  3. Retrieve the label index with the highest cosine similarity score.
  4. If the score is higher than the `0.6` threshold, map it.
* **Output**: A standardized column string or `"unknown"`.

### Step 4: Tier 4 LLM Processing & Reconciliation
* **Implementation**: `classify_columns_llm_batch(cols)` in `classifier_core.py`
* **Input**: List of raw columns.
* **Process**:
  1. Batch the columns (default size is 5) to optimize HTTP payload response times.
  2. Build a JSON prompt containing instructions for abbreviation expansion, standardization, and domain grouping.
  3. Send an HTTP POST request to the local Ollama API (`/api/generate`) with a low temperature of `0.1` (to enforce deterministic responses).
  4. Parse the LLM's JSON response and compare it against the SBERT output.
  5. **Resolution Rule**: If SBERT returned `"unknown"`, or if SBERT and LLM differ, prefer the LLM's standardized output.
* **Output**: Final mappings of raw column headers to standardized names.

### Step 5: Voting & Tie Breaking
* **Implementation**: `classify_industry(std_columns)` and `classify_industry_llm_fallback(raw_columns)`
* **Input**: Standardized columns.
* **Process**:
  1. Map each column against industry keyword sets (Banking, Healthcare, Insurance, Petroleum).
  2. Accumulate votes for each industry.
  3. Add the LLM's custom predictions (from batch processing) to the keyword tally.
  4. If there's a tie, or if the maximum score is 0, issue an industry tie-breaker request to Ollama to make the final choice.
  5. Apply the final override: if strong insurance indicators exist (e.g., `policy_id`, `premium_amount`, `claim_amount`), default to Insurance.
* **Output**: Final detected industry domain, mappings, and scores.

---

## 4. Key Architectural Trade-offs

| Design Decision | Trade-off / Disadvantage | Advantage / Justification |
| :--- | :--- | :--- |
| **Heuristics + SBERT First** | Requires maintaining abbreviation maps and synonyms dictionaries. | High throughput (milliseconds) for standard columns, saving computing resources. |
| **Local LLM Batching (Size 5)** | Increases logic complexity (requires chunking loops and parsing logic). | Prevents local HTTP server generation timeouts and handles high volumes reliably. |
| **Hybrid SBERT / LLM Reconciliation** | Occasional mismatches if SBERT and LLM disagree on edge cases. | Maximizes precision: SBERT handles common semantic synonyms, while LLM handles context-heavy abbreviations. |
| **Streamlit Web Framework** | Limited layout customization compared to React/Angular. | 100% Python integration, rapid prototyping, and direct integration with machine learning packages. |

## 5. Architectural Critique: Raw vs. Standardized Column Transmission

In an interview, you may be asked to analyze the efficiency of the current data flow. 

### The Question:
*Why do we send raw columns to the LLM instead of standardizing them first and sending only the unresolved ones?*

### The Breakdown:
1. **Why Raw Columns are Necessary**: If a column is unclassifiable by heuristics and SBERT, it is labeled as `"unknown"`. If we discard the raw column names and only send standardized terms to the LLM, the LLM will receive a list of `"unknown"` placeholders. The LLM needs the original raw abbreviation (e.g. `pt_diag_cd`) to perform semantic expansion.
2. **The Context Advantage**: Raw columns provide contextual cues. An ambiguous header like `val` can mean `transaction_amount` (when alongside `cust_id`) or `test_results` (when alongside `patient_id`). Sending all raw columns together allows the LLM to use the dataset's entire schema context to resolve abbreviations.
3. **The Bottleneck**: Sending already-classified columns to the LLM is computationally redundant and increases local inference latency.

### The Interview-Grade Optimization Response:
> *"To optimize this pipeline, we can implement a **hybrid context-passing strategy**: first run the fast lexical matcher and SBERT model to resolve standard columns. Then, filter out the resolved columns and identify the unresolved ones. When querying the local LLM, send only the unresolved raw columns for classification, but include the resolved standard columns in the system prompt as reference context. This maintains the disambiguation accuracy of the LLM while reducing input tokens and inference latency."*

---

## 6. Interview Q&A Cheatsheet
* **Question**: *Explain your batching strategy for the local LLM. Why did you choose batch size 5?*
* **Answer**: *"When processing local LLM inference on consumer-grade CPUs or entry-level GPUs, long token generation prompts cause server timeouts. A large batch size (e.g. 50 columns) increases memory usage and latency. Through testing, we found that a batch size of 5 columns provides the sweet spot: it is small enough to avoid HTTP client timeouts (set to 90 seconds) but large enough to reduce the total number of round-trip HTTP requests to Ollama."*
* **Question**: *What happens if the SBERT model fails to load at startup (e.g., due to system crashes)?*
* **Answer**: *"We wrapped model loading in a robust try-except block. If a system failure or dependency issue occurs (or if the `DISABLE_SBERT=1` environment variable is set), SBERT fails gracefully. The pipeline automatically falls back to our fast heuristics, sequence matching, and local LLM modules, ensuring the application remains functional."*

---

## 7. Study Assessment Questions
Please answer the following questions to lock in your understanding of the workflow:
1. What are the three operational boundaries of this project, and how do they communicate?
2. Explain the process of "Lexical Normalization". What does it do to the column `pt_acc_bal_usd` step-by-step?
3. SBERT and LLM predictions are combined during column classification. Which one takes precedence, and under what rules?
4. What is the default batch size for LLM queries in the core pipeline, and why was it chosen?
5. If the voting tally results in a score of `{"Banking": 0, "Healthcare": 0, "Insurance": 0, "Petroleum": 0}`, how does the system determine the final industry?

