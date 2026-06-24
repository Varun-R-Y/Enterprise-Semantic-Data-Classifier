import json
import re
import requests
from difflib import SequenceMatcher

try:
    import streamlit as st
except ImportError:
    st = None

if st is not None:
    cache_decorator = st.cache_resource
else:
    def cache_decorator(func):
        return func


# ---------------------------------------------------------
# Mappings and Configurations
# ---------------------------------------------------------
abbreviation_map = {
    "txn": "transaction",
    "amt": "amount",
    "acc": "account",
    "cust": "customer",
    "bal": "balance",
    "pt": "patient",
    "diag": "diagnosis",
    "wl": "well",
    "prsr": "pressure",
    "bp": "blood_pressure",
    "xfer": "transfer",
    "cr": "credit",
    "usr": "user",
    "ref": "refinery",
    "temp": "temperature",
    "avg": "average",
    "cd": "code",
    "plcy": "policy",
    "st": "status",
    "rt": "rate",
    "lvl": "level"
}

semantic_map = {
    "dob": "age",
    "birth": "age",
    "funds": "balance",
    "amount": "transaction_amount",
    "value": "transaction_amount",
    "payment": "transaction_amount"
}

# The standardized mappings extracted from the notebook
final_groups = {
    'customerid': 'customer_id',
    'customer_id': 'customer_id',
    'id': 'id',
    'age': 'age',
    'person_age': 'age',
    'gender': 'gender',
    'custgender': 'gender',
    'balance': 'balance',
    'custaccountbalance': 'balance',
    'creditscore': 'credit_score',
    'credit_score': 'credit_score',
    'income': 'income',
    'annual_income': 'income',
    'person_income': 'income',
    'loan_amount': 'loan_amount',
    'loan_amnt': 'loan_amount',
    'loan_status': 'loan_status',
    'current_debt': 'debt',
    'debt_to_income_ratio': 'income_ratio',
    'occupation_status': 'employment',
    'years_employed': 'employment',
    'person_emp_length': 'employment',
    'transactionamount_inr': 'transaction_amount',
    'total_amount_withdrawn': 'transaction_amount',
    'amount_withdrawn_other_card': 'transaction_amount',
    'amount_withdrawn_xyz_card': 'transaction_amount',
    'time': 'transaction_time',
    'transactiontime': 'transaction_time',
    'step': 'transaction_time',
    'transaction_date': 'transaction_date',
    'transactiondate': 'transaction_date',
    'isfraud': 'fraud_flag',
    'isflaggedfraud': 'fraud_flag',
    'class': 'fraud_flag',
    'active_member': 'account_activity',
    'isactivemember': 'account_activity',
    'numofproducts': 'products',
    'products_number': 'products',
    'loan_intent': 'loan_intent',
    'loan_grade': 'loan_related',
    'loan_percent_income': 'loan_related',
    'loan_to_income_ratio': 'income_ratio',
    'payment_to_income_ratio': 'income_ratio',
    'no_of_withdrawals': 'transaction_count',
    'no_of_other_card_withdrawals': 'transaction_count',
    'no_of_xyz_card_withdrawals': 'transaction_count',
    'country': 'location',
    'geography': 'location',
    'custlocation': 'location',
    'estimated_salary': 'salary',
    'estimatedsalary': 'salary',
    'credit_card': 'credit_card_flag',
    'creditcard': 'credit_card_flag',
    'hascrcard': 'credit_card_flag',
    'cd_account': 'account_type',
    'securities_account': 'account_type',
    'surname': 'customer_name',
    'nameorig': 'customer_name',
    'namedest': 'customer_name',
    'transactionid': 'transaction_id',
    'personal_loan': 'loan_flag',
    'education': 'demographics',
    'family': 'demographics',
    'zip_code': 'demographics',
    'loan_int_rate': 'loan_int_rate',
    'transaction_amount': 'transaction_amount',

    # Insurance mappings
    'bmi': 'bmi',
    'children': 'children',
    'smoker': 'smoker',
    'region': 'location',
    'charges': 'insurance_charges',
    'sex': 'gender',
    'coverage': 'coverage',
    'deductible': 'deductible',
    'beneficiary': 'beneficiary',
    'policy': 'policy',
    'insured': 'insured',
    'claim': 'claim',
    'premium': 'premium',

    # Healthcare mappings
    'patientid': 'patient_id',
    'patient_id': 'patient_id',
    'appointmentid': 'appointment_id',
    'appointment_id': 'appointment_id',
    'medical_condition': 'medical_condition',
    'blood_type': 'blood_type',
    'date_of_admission': 'admission_date',
    'admission_date': 'admission_date',
    'discharge_date': 'discharge_date',
    'doctor': 'doctor_name',
    'hospital': 'hospital_name',
    'insurance_provider': 'insurance_provider',
    'billing_amount': 'billing_amount',
    'room_number': 'room_number',
    'admission_type': 'admission_type',
    'medication': 'medication',
    'test_results': 'test_results',
    'scheduledday': 'scheduled_date',
    'appointmentday': 'appointment_date',
    'neighbourhood': 'location',
    'hipertension': 'hypertension',
    'handcap': 'handicap',

    # Petroleum & Energy mappings
    'refinery': 'refinery_name',
    'crude': 'crude',
    'gas': 'gas',
    'pipeline': 'pipeline',
    'reservoir': 'reservoir',
    'barrel': 'barrel',
    'fuel': 'fuel',
    'oil': 'oil',
    'brent_usd': 'oil_price',
    'wti_usd': 'oil_price',
    'mar7_usd': 'oil_price',
    'destination_arrival_date': 'arrival_date',
    'origin_departure_date': 'departure_date',
    'destination_net_weight': 'net_weight',
    'origin_net_weight': 'net_weight',
    'work_shift': 'work_shift',
    'oil_import_dep': 'oil_import_dependency',
    'gdp_impact_pct': 'gdp_impact',
    'avgtemperature': 'temperature',
    'aep_mw': 'energy_consumption_mw',
    'comed_mw': 'energy_consumption_mw',
    'dayton_mw': 'energy_consumption_mw',
    'deok_mw': 'energy_consumption_mw',
    'dom_mw': 'energy_consumption_mw',
    'duq_mw': 'energy_consumption_mw',
    'ekpc_mw': 'energy_consumption_mw',
    'fe_mw': 'energy_consumption_mw',
    'ni_mw': 'energy_consumption_mw',
    'pjm_load_mw': 'energy_consumption_mw',
    'pjme_mw': 'energy_consumption_mw',
    'pjmw_mw': 'energy_consumption_mw',
    'amount_change': 'price_change',
    'pct_increase': 'price_change_pct',
    'inflation_risk': 'inflation_risk',
    'vulnerability': 'vulnerability',

    # Auto & Medical Insurance mappings
    'vehicle_age': 'vehicle_age',
    'age_of_car': 'vehicle_age',
    'ageofvehicle': 'vehicle_age',
    'vehicle_damage': 'vehicle_damage',
    'vehicleprice': 'vehicle_price',
    'vehiclecategory': 'vehicle_category',
    'driverrating': 'driver_rating',
    'fault': 'fault',
    'fraudfound_p': 'fraud_flag',
    'policereportfiled': 'police_report',
    'witnesspresent': 'witness_present',
    'policynumber': 'policy_id',
    'policytype': 'policy_type',
    'basepolicy': 'policy_type',
    'annual_premium': 'premium_amount',
    'maritalstatus': 'marital_status',
    'customer_age': 'age',
    'age_of_policyholder': 'age',
    'ageofpolicyholder': 'age',
    'claims_severity': 'claims_severity',
    'claims_frequency': 'claims_frequency',
    'claim': 'claim_status',
    'bloodpressure': 'blood_pressure',
    'diabetic': 'diabetic',

    # Healthcare (Clinical & Diagnostic) mappings
    'trestbps': 'blood_pressure',
    'chol': 'cholesterol',
    'thalach': 'max_heart_rate',
    'cp': 'chest_pain_type',
    'fbs': 'fasting_blood_sugar',
    'restecg': 'resting_ecg',
    'exang': 'exercise_angina',
    'oldpeak': 'st_depression',
    'slope': 'st_slope',
    'ca': 'major_vessels',
    'thal': 'thalassemia',
    'heart_disease': 'heart_disease',
    'stroke': 'stroke',
    'glucose': 'glucose_level',
    'avg_glucose_level': 'glucose_level',
    'insulin': 'insulin',
    'pregnancies': 'pregnancies',
    'diabetespedigreefunction': 'diabetes_pedigree',
    'skinthickness': 'skin_thickness',
    'smoking_status': 'smoker',
    'residence_type': 'location',
    'work_type': 'employment'
}

industry_keywords = {
    "Banking": [
        "customer_id", "age", "gender", "balance", "credit_score", "income", 
        "loan_amount", "loan_status", "debt", "income_ratio", "employment", 
        "transaction_amount", "transaction_time", "transaction_date", "fraud_flag", 
        "account_activity", "products", "loan_intent", "loan_related", 
        "transaction_count", "location", "salary", "credit_card_flag", 
        "account_type", "customer_name", "transaction_id", "loan_flag", 
        "demographics", "loan_int_rate"
    ],
    "Insurance": [
        "policy_id", "premium_amount", "claim_amount",
        "coverage", "claim_status", "insured_person",
        "policy_type", "claim_date", "insurance_charges",
        "bmi", "smoker", "children", "vehicle_age", 
        "vehicle_damage", "vehicle_price", "vehicle_category", 
        "driver_rating", "marital_status", "blood_pressure", 
        "diabetic", "police_report", "witness_present", 
        "claims_severity", "claims_frequency",
        "deductible", "beneficiary", "policy", "insured", 
        "claim", "premium"
    ],
    "Healthcare": [
        "patient_id", "diagnosis", "treatment",
        "admission_date", "discharge_date",
        "doctor_name", "hospital_name", "medical_condition",
        "blood_type", "medication", "test_results",
        "billing_amount", "hypertension", "appointment_id",
        "glucose_level", "cholesterol", "max_heart_rate",
        "chest_pain_type", "fasting_blood_sugar", "resting_ecg",
        "exercise_angina", "st_depression", "st_slope",
        "major_vessels", "thalassemia", "heart_disease",
        "stroke", "insulin", "pregnancies", "diabetes_pedigree",
        "skin_thickness", "blood_pressure", "glucose",
        "patient_history", "medical_history", "doctor_notes",
        "hospital", "doctor", "admission", "discharge",
        "systolic", "diastolic"
    ],
    "Petroleum": [
        "well_id", "production_volume", "oil_rate",
        "gas_rate", "pressure", "temperature",
        "location", "refinery_name", "oil_price",
        "net_weight", "work_shift", "oil_import_dependency",
        "strait_hormuz", "energy_consumption_mw", "price_change",
        "price_change_pct", "inflation_risk", "vulnerability",
        "crude", "gas", "pipeline", "reservoir", "barrel", 
        "fuel", "oil"
    ]
}

# Dynamically ensure all industry keywords exist in final_groups
# This guarantees SBERT and exact matching can predict them!
for industry, keywords in industry_keywords.items():
    for kw in keywords:
        if kw not in final_groups:
            final_groups[kw] = kw

# The known unique standardized column names for SBERT
known_columns = list(set(final_groups.values()))

# ---------------------------------------------------------
# SBERT Initialization
# ---------------------------------------------------------
@cache_decorator
def load_sbert_model():
    import os
    if os.environ.get("DISABLE_SBERT") == "1":
        print("SBERT loading bypassed (DISABLE_SBERT=1). Running in fallback mode.")
        return None, None
    print("Initializing SBERT Model... This only runs once!")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(known_columns)
        return model, embeddings
    except Exception as e:
        print(f"Warning: Could not load SBERT ({e}). Running in fallback mode.")
        return None, None

# ---------------------------------------------------------
# Ollama / LLM Integration
# ---------------------------------------------------------
def parse_json_response(text):
    # Extract JSON block
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if not match:
        return None
    json_text = match.group()

    # Remove invalid labels (keys without quotes) like: key:
    json_text = re.sub(r'\b[a-zA-Z_]+\s*:', '', json_text)
    # Fix trailing commas
    json_text = re.sub(r',\s*}', '}', json_text)

    try:
        return json.loads(json_text)
    except Exception:
        try:
            return json.loads(text.strip())
        except Exception:
            return None

def build_prompt_batch(columns):
    return f"""
You are an enterprise semantic metadata expert.

Analyze these dataset column names:
{json.dumps(columns)}

Tasks for each column:
1. Expand abbreviations (e.g. txn -> transaction, amt -> amount)
2. Predict a standardized semantic label (e.g. loan_amount, customer_id, diagnosis)
3. Predict ONLY one industry from:
- Banking
- Healthcare
- Insurance
- Petroleum

Return ONLY a valid JSON object matching the following structure exactly, with no explanations or markdown:
{{
    "columns": {{
        "raw_column_name": {{
            "expanded": "standardized_column_name",
            "semantic_label": "Human Readable Semantic Label",
            "industry": "Predicted Industry"
        }}
    }}
}}
"""

def classify_columns_llm_batch(cols):
    if not cols:
        return {}
        
    # Split cols into batches of size 5 to prevent LLM generation timeout and slow response
    batch_size = 5
    all_results = {}
    
    for i in range(0, len(cols), batch_size):
        batch_cols = cols[i:i+batch_size]
        prompt = build_prompt_batch(batch_cols)
        payload = {
            "model": "phi3",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 1024
            }
        }
        try:
            response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=90)
            response.raise_for_status()
            result = response.json()["response"]
            parsed = parse_json_response(result)
            
            batch_res = {}
            if parsed and "columns" in parsed:
                batch_res = parsed["columns"]
            elif parsed and isinstance(parsed, dict):
                if any(c in parsed for c in batch_cols):
                    batch_res = parsed
            
            for k, v in batch_res.items():
                all_results[k] = v
                all_results[k.lower()] = v
                all_results[k.strip()] = v
        except Exception as e:
            print(f"Ollama batch connection error for batch starting at {i}: {e}")
            
    return all_results

def classify_column_llm(col):
    res = classify_columns_llm_batch([col])
    val = res.get(col) or res.get(col.lower()) or res.get(col.strip())
    return val

def standardize_llm_output(expanded_name):
    if not expanded_name:
        return "unknown"
    norm_name = normalize(expanded_name)
    if norm_name in final_groups:
        return final_groups[norm_name]
    tokens = norm_name.split("_")
    for t in tokens:
        if t in final_groups:
            return final_groups[t]
        if t in semantic_map:
            return semantic_map[t]
    return "unknown"

# ---------------------------------------------------------
# Core Logic Functions
# ---------------------------------------------------------
def normalize(col):
    col = col.lower()
    col = re.sub(r'[^a-z0-9]', '_', col)
    col = re.sub(r'_+', '_', col)
    col = col.strip('_')

    parts = col.split("_")
    expanded = [abbreviation_map.get(p, p) for p in parts]
    
    return "_".join(expanded)

def smart_similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

def classify_column(col, model, known_embeddings):
    col_norm = normalize(col)

    # STEP 1: Direct match
    if col_norm in final_groups:
        return final_groups[col_norm]

    # STEP 2: Token-based shortcut & semantic expansion
    tokens = col_norm.split("_")
    
    for t in tokens:
        if t in final_groups:
            return final_groups[t]
        if t in semantic_map:
            return semantic_map[t]

    # STEP 3: Fallback to SequenceMatcher similarity just like notebook logic
    best_match = None
    best_score = 0

    for key in final_groups:
        score = smart_similarity(col_norm, key)
        if score > best_score:
            best_score = score
            best_match = key

    if best_score > 0.7:
        return final_groups[best_match]

    # STEP 4: SBERT Embedding similarity
    if model is not None and known_embeddings is not None:
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            col_embedding = model.encode([col_norm])
            sims = cosine_similarity(col_embedding, known_embeddings)[0]
            
            best_idx = sims.argmax()
            best_sbert_score = sims[best_idx]
            
            if best_sbert_score > 0.6:
                matched_col = known_columns[best_idx]
                return matched_col
        except Exception:
            pass

    return "unknown"

def classify_industry(std_columns):
    scores = {k: 0 for k in industry_keywords}

    for col in std_columns:
        for industry, keywords in industry_keywords.items():
            if col in keywords:
                scores[industry] += 1

    # OVERRIDE: Healthcare Insurance Conflict
    # If the dataset contains strong insurance indicators (policies, claims, premiums),
    # force classification to Insurance, even if Healthcare scored higher due to patient traits.
    insurance_strong_indicators = [
        "policy_id", "premium_amount", "claim_amount", 
        "insurance_charges", "claim_status", "claims_severity"
    ]
    has_strong_insurance = any(col in insurance_strong_indicators for col in std_columns)
    
    if has_strong_insurance and scores.get("Healthcare", 0) > 0:
        # Boost insurance score artificially or simply override
        return "Insurance", scores

    best_industry = max(scores, key=scores.get)
    # If no scores are strictly greater than 0, return Unknown (optional safety)
    if scores[best_industry] == 0:
        return "Unknown", scores
        
    return best_industry, scores

def classify_industry_llm_fallback(raw_columns):
    """
    Directly query the LLM to strictly classify the list of columns into one of the four industries.
    """
    if not raw_columns:
        return "Unknown"
    
    prompt = f"""You are an enterprise semantic metadata expert.

Analyze this list of dataset column names:
{json.dumps(raw_columns)}

Based on these column names, you MUST select exactly one industry from the following list that best fits the dataset:
- Banking
- Healthcare
- Insurance
- Petroleum

Response format: Return ONLY the name of the selected industry (Banking, Healthcare, Insurance, or Petroleum). Do NOT include any explanations, introduction, markdown, or punctuation.
"""
    payload = {
        "model": "phi3",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 10
        }
    }
    try:
        response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=45)
        response.raise_for_status()
        result = response.json()["response"].strip()
        # Clean up any non-alphabetic characters
        clean_result = re.sub(r'[^a-zA-Z]', '', result)
        for ind in ["Banking", "Healthcare", "Insurance", "Petroleum"]:
            if clean_result.lower() == ind.lower() or ind.lower() in clean_result.lower():
                return ind
    except Exception as e:
        print(f"Ollama industry fallback error: {e}")
    return "Unknown"

def process_columns(raw_columns):
    """
    Main pipeline function to process a list of raw columns.
    Combines SBERT and Local LLM (Ollama/phi3) classifications.
    Returns: The detected industry, a list of (raw, standardized) tuples, and industry scores.
    """
    # Load or retrieve cached SBERT model
    model, known_embeddings = load_sbert_model()

    # Get LLM batch classification (ONE query for all columns in the dataset)
    llm_batch_results = classify_columns_llm_batch(raw_columns)

    std_columns = []
    llm_industries = []
    mappings = []

    for col in raw_columns:
        # 1. Get SBERT output
        sbert_std = classify_column(col, model, known_embeddings)
        
        # 2. Get LLM output from batch results
        llm_res = llm_batch_results.get(col) or llm_batch_results.get(col.lower()) or llm_batch_results.get(col.strip())
        if llm_res and isinstance(llm_res, dict):
            llm_expanded = llm_res.get("expanded") or llm_res.get("standardized")
            llm_std = standardize_llm_output(llm_expanded)
            llm_ind = llm_res.get("industry") or "Unknown"
        else:
            llm_std = "unknown"
            llm_ind = "Unknown"
            
        # 3. Compare and merge (Prefer LLM if different and valid)
        if llm_std == "unknown" or llm_std == "":
            final_std = sbert_std
        elif sbert_std == llm_std:
            final_std = sbert_std
        else:
            # They are different, prefer LLM
            final_std = llm_std
            
        std_columns.append(final_std)
        if llm_ind and llm_ind != "Unknown":
            llm_industries.append(llm_ind)
            
        mappings.append((col, final_std))
        
    # Compute keyword-based industry and scores
    sbert_industry, scores = classify_industry(std_columns)
    
    # Add LLM industry votes to scores to keep them in sync
    for ind in llm_industries:
        if not ind:
            continue
        clean_ind = str(ind).strip().strip('"').strip("'").title()
        # Fallback keyword matching for votes
        for key in scores:
            if key.lower() == clean_ind.lower() or key.lower() in clean_ind.lower() or clean_ind.lower() in key.lower():
                scores[key] += 1
                break
            
    # Compute final industry based on updated scores, resolving ties using the LLM
    best_industry = max(scores, key=scores.get)
    max_score = scores[best_industry]
    top_industries = [k for k, v in scores.items() if v == max_score and v > 0]
    
    called_fallback = False
    if len(top_industries) > 1 or max_score == 0:
        # Fallback to direct LLM classification to break the tie or resolve Unknown
        final_industry = classify_industry_llm_fallback(raw_columns)
        called_fallback = True
    else:
        final_industry = best_industry
        
    # OVERRIDE: Healthcare Insurance Conflict
    insurance_strong_indicators = [
        "policy_id", "premium_amount", "claim_amount", 
        "insurance_charges", "claim_status", "claims_severity"
    ]
    has_strong_insurance = any(col in insurance_strong_indicators for col in std_columns)
    if has_strong_insurance and scores.get("Healthcare", 0) > 0:
        final_industry = "Insurance"
        
    # If final_industry is still Unknown, do a final direct LLM fallback call
    if (final_industry == "Unknown" or final_industry == "") and not called_fallback:
        final_industry = classify_industry_llm_fallback(raw_columns)
        
    return final_industry, mappings, scores
