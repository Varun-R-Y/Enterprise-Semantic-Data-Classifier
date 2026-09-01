# Detailed System Data Flow Walkthrough

This document traces the exact step-by-step execution path of raw dataset headers in the background of the **Industry-Aware Semantic Column Classifier** project.

We will trace a real-world example input list of columns:
`["pt_id", "txn_amt", "policy_no", "unnamed_0"]`

---

## The Complete End-to-End Execution Trace

### Phase 1: User Input & Ingestion (UI Client)
1. The user inputs the string `"pt_id, txn_amt, policy_no, unnamed_0"` into the Streamlit UI or uploads a CSV containing these headers.
2. The client code (`app.py`) splits the input string by commas/newlines and strips whitespace:
   `raw_columns = ["pt_id", "txn_amt", "policy_no", "unnamed_0"]`
3. The client calls the core pipeline function:
   `industry, mappings, scores = process_columns(raw_columns)`

---

### Phase 2: Core Execution Pipeline (`classifier_core.py`)

#### Step A: SBERT Model Loading (`load_sbert_model()`)
1. The system checks if the SentenceTransformer model (`all-MiniLM-L6-v2`) and pre-computed target embeddings are already loaded in memory (via `@cache_decorator`).
2. If this is the application startup:
   * SBERT loads the model from disk (or downloads it to `~/.cache`).
   * It takes the target labels list (`known_columns`) and calls `model.encode(known_columns)` to convert them into dense vector embeddings of size 384.
   * It caches these vectors in RAM.
3. If it is a subsequent run, the cached vectors are retrieved in 0ms.

#### Step B: LLM Inferences Batching (`classify_columns_llm_batch()`)
1. Before performing any heuristic match, the pipeline sends all 4 raw columns in a single batch (default batch size is 5) to the local Ollama API running the `phi3` model.
2. It sends an HTTP POST request to `http://localhost:11434/api/generate` with a JSON payload containing the prompt.
3. Ollama processes the prompt and returns a JSON response structure:
   ```json
   {
       "columns": {
           "pt_id": {"expanded": "patient_id", "semantic_label": "Patient Identifier", "industry": "Healthcare"},
           "txn_amt": {"expanded": "transaction_amount", "semantic_label": "Transaction Amount", "industry": "Banking"},
           "policy_no": {"expanded": "policy_number", "semantic_label": "Policy Number", "industry": "Insurance"},
           "unnamed_0": {"expanded": "unknown", "semantic_label": "Unknown", "industry": "Unknown"}
       }
   }
   ```
4. The system runs `parse_json_response()` using regex to strip markdown backticks and clean trailing commas, outputting a Python dictionary `llm_batch_results`.

#### Step C: Individual Column Resolution Loop
The system iterates through each column: `for col in raw_columns:`

##### Iteration 1: `col = "pt_id"`
1. It calls `classify_column("pt_id", model, known_embeddings)`:
   * **Normalization**: Splits `"pt_id"` into tokens `["pt", "id"]`. Maps `"pt"` to `"patient"` using the abbreviation map. Joins them back: `"patient_id"`.
   * **Direct Match**: Looks up `"patient_id"` in `final_groups`. A direct match is found mapping `'patient_id': 'patient_id'`.
   * **Bypass**: SBERT and SequenceMatcher are completely bypassed.
   * Returns: `sbert_std = "patient_id"`.
2. It checks the LLM batch results:
   * Extracts LLM prediction for `"pt_id"` $\rightarrow$ `"expanded": "patient_id"`.
   * Calls `standardize_llm_output("patient_id")` which maps it to `llm_std = "patient_id"`.
3. **Reconciliation**:
   * SBERT output (`"patient_id"`) and LLM output (`"patient_id"`) match.
   * Final assignment: `final_std = "patient_id"`.
   * Mappings appends: `("pt_id", "patient_id")`.
   * Target industry appends: `"Healthcare"`.

##### Iteration 2: `col = "txn_amt"`
1. It calls `classify_column("txn_amt", model, known_embeddings)`:
   * **Normalization**: Splits `"txn_amt"` into tokens `["txn", "amt"]`. Maps `"txn"` to `"transaction"` and `"amt"` to `"amount"`. Joins them back: `"transaction_amount"`.
   * **Direct Match**: Looks up `"transaction_amount"` in `final_groups`. Direct match is found: `'transaction_amount': 'transaction_amount'`.
   * Returns: `sbert_std = "transaction_amount"`.
2. It checks the LLM batch results:
   * Extracts LLM prediction for `"txn_amt"` $\rightarrow$ `"expanded": "transaction_amount"`.
   * Maps it via `standardize_llm_output` to `llm_std = "transaction_amount"`.
3. **Reconciliation**:
   * Both match. `final_std = "transaction_amount"`.
   * Mappings appends: `("txn_amt", "transaction_amount")`.
   * Target industry appends: `"Banking"`.

##### Iteration 3: `col = "policy_no"`
1. It calls `classify_column("policy_no", model, known_embeddings)`:
   * **Normalization**: `col_norm = "policy_no"`.
   * **Direct Match**: `"policy_no"` is not in `final_groups`.
   * **Token Check**: Checks tokens `["policy", "no"]`. Finds `'policy': 'policy'` in `final_groups`.
   * Returns: `sbert_std = "policy"`.
2. It checks the LLM batch results:
   * Extracts LLM prediction for `"policy_no"` $\rightarrow$ `"expanded": "policy_number"`.
   * Calls `standardize_llm_output("policy_number")` $\rightarrow$ normalizes to `"policy_number"` $\rightarrow$ maps to `final_groups['policynumber']` which is `"policy_id"`.
   * Returns: `llm_std = "policy_id"`.
3. **Reconciliation**:
   * SBERT output (`"policy"`) and LLM output (`"policy_id"`) are different.
   * **Resolution Rule**: Prefer LLM output. Final assignment: `final_std = "policy_id"`.
   * Mappings appends: `("policy_no", "policy_id")`.
   * Target industry appends: `"Insurance"`.

##### Iteration 4: `col = "unnamed_0"`
1. It calls `classify_column("unnamed_0", model, known_embeddings)`:
   * **Normalization**: `col_norm = "unnamed_0"`.
   * **Direct & Token Match**: No match found in `final_groups` or `semantic_map`.
   * **SequenceMatcher**: Compares `"unnamed_0"` against all targets. No similarity score exceeds `0.7`.
   * **SBERT Embedding Similarity**: Generates vector representation for `"unnamed_0"` and calculates cosine similarity against targets. No score exceeds `0.6`.
   * Returns: `sbert_std = "unknown"`.
2. It checks LLM batch results:
   * Extracts LLM prediction $\rightarrow$ `"expanded": "unknown"`.
   * Maps via `standardize_llm_output` to `llm_std = "unknown"`.
3. **Reconciliation**:
   * Both are `"unknown"`. Final assignment: `final_std = "unknown"`.
   * Mappings appends: `("unnamed_0", "unknown")`.
   * Target industry appends: `"Unknown"`.

---

### Phase 3: Voting and Industry Categorization
After checking all columns, the pipeline has resolved:
* `std_columns = ["patient_id", "transaction_amount", "policy_id", "unknown"]`
* `llm_industries = ["Healthcare", "Banking", "Insurance", "Unknown"]`

#### Step A: Keyword Voting Engine
The system calls `classify_industry(std_columns)`. It runs keyword matching against the standardized columns:
* `"patient_id"` is a Healthcare keyword. (+1 Healthcare)
* `"transaction_amount"` is a Banking keyword. (+1 Banking)
* `"policy_id"` is an Insurance keyword. (+1 Insurance)
* `"unknown"` is not registered. (0 votes)

This results in initial voting scores:
`{"Banking": 1, "Insurance": 1, "Healthcare": 1, "Petroleum": 0}`

#### Step B: Aggregating LLM Votes
The pipeline iterates through the industry votes predicted by the LLM (`llm_industries`):
* Adds vote for `"Healthcare"` $\rightarrow$ Healthcare = 2
* Adds vote for `"Banking"` $\rightarrow$ Banking = 2
* Adds vote for `"Insurance"` $\rightarrow$ Insurance = 2
* Adds vote for `"Unknown"` (ignored)

Aggregated voting scores:
`{"Banking": 2, "Insurance": 2, "Healthcare": 2, "Petroleum": 0}`

#### Step C: Resolving Ties (LLM Fallback)
1. The pipeline checks the highest score: `max_score = 2`.
2. It identifies the top candidates: `["Banking", "Insurance", "Healthcare"]`.
3. Because multiple industries are tied, the system calls `classify_industry_llm_fallback(raw_columns)`:
   * Sends the raw list `["pt_id", "txn_amt", "policy_no", "unnamed_0"]` to Ollama.
   * Ollama evaluates the headers and determines the overall context points towards `"Insurance"`.
   * Sets: `final_industry = "Insurance"`.

#### Step D: Conflict Override
1. The system checks if any of the standardized columns in `std_columns` contain a strong Insurance override keyword (`"policy_id"`, `"premium_amount"`, `"claim_amount"`, `"insurance_charges"`, `"claim_status"`, `"claims_severity"`).
2. It finds `"policy_id"` in `std_columns`.
3. It triggers the override, forcing `final_industry = "Insurance"`.

---

### Phase 4: Output Generation (UI Rendering)
1. `process_columns` returns the tuple:
   `("Insurance", [("pt_id", "patient_id"), ...], {"Banking": 2, "Insurance": 2, "Healthcare": 2, "Petroleum": 0})`
2. Streamlit's `app.py` displays:
   * A blue badge indicating: **Detected Industry: Insurance**.
   * A table showing the mapped column relations.
   * A collapsible expander containing the raw voting scores JSON object.
