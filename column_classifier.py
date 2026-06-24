"""
Industry-Aware Semantic Column Classifier
==========================================
Uses Ollama (phi3) running locally to classify dataset columns
with industry-specific semantic labels.

Requirements:
    pip install requests colorama

Usage:
    python column_classifier.py
    python column_classifier.py --input columns_data.json
    python column_classifier.py --input columns_data.json --model phi3 --output results.json
"""

import json
import re
import time
import argparse
import os
import sys
from datetime import datetime

try:
    import requests
except ImportError:
    print("[ERROR] 'requests' not installed. Run: pip install requests")
    sys.exit(1)

try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False
    class Fore:
        GREEN = YELLOW = RED = CYAN = MAGENTA = BLUE = WHITE = ""
    class Style:
        BRIGHT = RESET_ALL = DIM = ""

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434"
DEFAULT_MODEL = "phi3"
REQUEST_TIMEOUT = 120  # seconds per dataset

# Industry-specific fallback vocabulary (used if LLM output can't be parsed)
INDUSTRY_VOCAB = {
    "Banking": {
        "customer_id": "Account Holder ID",
        "customerid":  "Account Holder ID",
        "cust_id":     "Account Holder ID",
        "id":          "Record ID",
        "rownumber":   "Row Sequence Number",
        "surname":     "Account Holder Surname",
        "creditscore":  "Credit Risk Score",
        "credit_score": "Credit Risk Score",
        "geography":   "Account Holder Country",
        "country":     "Account Holder Country",
        "gender":      "Account Holder Gender",
        "age":         "Account Holder Age",
        "tenure":      "Account Tenure (Years)",
        "balance":     "Account Balance",
        "numofproducts":"Number of Bank Products",
        "products_number":"Number of Bank Products",
        "hascrcard":   "Has Credit Card",
        "credit_card": "Has Credit Card",
        "isactivemember":"Active Account Holder",
        "active_member":"Active Account Holder",
        "estimatedsalary":"Estimated Annual Salary",
        "estimated_salary":"Estimated Annual Salary",
        "exited":      "Account Churned",
        "churn":       "Account Churned",
        "transactionid":"Transaction Reference ID",
        "amount":      "Transaction Amount",
        "transaction_amount":"Transaction Amount",
        "transactiondate":"Transaction Date",
        "transactiontime":"Transaction Time",
        "custaccountbalance":"Account Balance",
        "custgender":  "Account Holder Gender",
        "custlocation":"Account Holder Location",
        "customerdob": "Account Holder Date of Birth",
        "isfraud":     "Fraud Flag",
        "isflaggedfraud":"System Flagged Fraud",
        "nameOrig":    "Originating Account ID",
        "nameDest":    "Destination Account ID",
        "oldbalanceorg":"Pre-Transaction Balance (Origin)",
        "newbalanceorig":"Post-Transaction Balance (Origin)",
        "oldbalancedest":"Pre-Transaction Balance (Dest)",
        "newbalancedest":"Post-Transaction Balance (Dest)",
        "type":        "Transaction Type",
        "step":        "Simulation Time Step",
        "loan_amount": "Loan Disbursement Amount",
        "loan_amnt":   "Loan Disbursement Amount",
        "loan_intent": "Loan Purpose",
        "loan_grade":  "Loan Risk Grade",
        "loan_status": "Loan Approval Status",
        "interest_rate":"Loan Interest Rate",
        "loan_int_rate":"Loan Interest Rate",
        "loan_percent_income":"Loan-to-Income Ratio",
        "debt_to_income_ratio":"Debt-to-Income Ratio",
        "credit_history_years":"Credit History Length",
        "cb_person_cred_hist_length":"Credit Bureau History Length",
        "cb_person_default_on_file":"Prior Default on Record",
        "defaults_on_file":"Prior Default on Record",
        "person_income":"Applicant Annual Income",
        "annual_income":"Applicant Annual Income",
        "person_age":  "Applicant Age",
        "person_home_ownership":"Applicant Home Ownership",
        "person_emp_length":"Applicant Employment Length",
        "savings_assets":"Savings & Assets",
        "current_debt":"Outstanding Debt",
        "delinquencies_last_2yrs":"Recent Delinquencies",
        "derogatory_marks":"Derogatory Credit Marks",
        "product_type":"Banking Product Type",
        "occupation_status":"Applicant Employment Status",
        "years_employed":"Years of Employment",
        "loan_to_income_ratio":"Loan-to-Income Ratio",
        "payment_to_income_ratio":"Payment-to-Income Ratio",
        "ccavg":       "Average Credit Card Spend",
        "mortgage":    "Mortgage Amount",
        "personal loan":"Personal Loan Approval",
        "securities account":"Securities Account Holder",
        "cd account":  "Certificate of Deposit Holder",
        "online":      "Online Banking User",
        "creditcard":  "Credit Card Holder",
        "income":      "Account Holder Income",
        "education":   "Account Holder Education",
        "family":      "Family Size",
        "zip code":    "Account Holder ZIP Code",
        "experience":  "Years of Work Experience",
        "atm name":    "ATM Terminal Name",
        "transaction date":"Transaction Date",
        "no of withdrawals":"Total Withdrawal Count",
        "total amount withdrawn":"Total Amount Withdrawn",
        "weekday":     "Day of Week",
        "festival religion":"Festival / Religious Holiday",
        "working day": "Working Day Flag",
        "holiday sequence":"Holiday Sequence Number",
        "time":        "Seconds Since First Transaction",
        "class":       "Fraud Class Label",
    },
    "Healthcare": {
        "patientid":   "Patient ID",
        "patient_id":  "Patient ID",
        "appointmentid":"Appointment Reference ID",
        "name":        "Patient Full Name",
        "age":         "Patient Age",
        "gender":      "Patient Gender",
        "blood type":  "Patient Blood Type",
        "medical condition":"Primary Diagnosis",
        "date of admission":"Hospital Admission Date",
        "doctor":      "Attending Physician",
        "hospital":    "Treatment Facility",
        "insurance provider":"Health Insurance Provider",
        "billing amount":"Medical Billing Amount",
        "room number":  "Hospital Room Number",
        "admission type":"Admission Category",
        "discharge date":"Patient Discharge Date",
        "medication":  "Prescribed Medication",
        "test results":"Diagnostic Test Results",
        "scheduledday":"Appointment Scheduled Date",
        "appointmentday":"Appointment Date",
        "neighbourhood":"Patient Neighbourhood",
        "scholarship": "Government Scholarship Recipient",
        "hipertension": "Hypertension Diagnosis",
        "diabetes":    "Diabetes Diagnosis",
        "alcoholism":  "Alcoholism Diagnosis",
        "handcap":     "Disability Status",
        "sms_received":"SMS Reminder Received",
        "showed_up":   "Appointment Attendance",
        "date.diff":   "Days Until Appointment",
        "pregnancies": "Number of Pregnancies",
        "glucose":     "Plasma Glucose Level",
        "bloodpressure":"Diastolic Blood Pressure",
        "skinthickness":"Triceps Skin Fold Thickness",
        "insulin":     "2-Hour Serum Insulin",
        "bmi":         "Body Mass Index",
        "diabetespedigreefunction":"Diabetes Pedigree Score",
        "outcome":     "Diabetes Diagnosis Outcome",
        "id":          "Patient Record ID",
        "hypertension":"Hypertension Flag",
        "heart_disease":"Heart Disease Flag",
        "ever_married":"Marital Status",
        "work_type":   "Occupation Type",
        "residence_type":"Residence Category",
        "avg_glucose_level":"Average Glucose Level",
        "smoking_status":"Smoking History",
        "stroke":      "Stroke Event",
        "sex":         "Patient Sex",
        "cp":          "Chest Pain Type",
        "trestbps":    "Resting Blood Pressure",
        "chol":        "Serum Cholesterol",
        "fbs":         "Fasting Blood Sugar Flag",
        "restecg":     "Resting ECG Result",
        "thalach":     "Maximum Heart Rate",
        "exang":       "Exercise-Induced Angina",
        "oldpeak":     "ST Depression (Exercise)",
        "slope":       "ST Slope",
        "ca":          "Major Vessels Count",
        "thal":        "Thalassemia Type",
        "target":      "Heart Attack Risk Label",
    },
    "Insurance": {
        "age":         "Policyholder Age",
        "sex":         "Policyholder Sex",
        "bmi":         "Policyholder BMI",
        "children":    "Number of Dependants",
        "smoker":      "Smoker Status",
        "region":      "Policyholder Region",
        "charges":     "Annual Insurance Premium",
        "policy_id":   "Insurance Policy ID",
        "policy_tenure":"Policy Duration (Years)",
        "age_of_car":  "Insured Vehicle Age",
        "age_of_policyholder":"Policyholder Age",
        "area_cluster":"Geographic Risk Cluster",
        "population_density":"Area Population Density",
        "make":        "Vehicle Manufacturer",
        "segment":     "Vehicle Segment",
        "model":       "Vehicle Model",
        "fuel_type":   "Vehicle Fuel Type",
        "max_torque":  "Vehicle Max Torque",
        "max_power":   "Vehicle Max Power",
        "engine_type": "Engine Type",
        "airbags":     "Number of Airbags",
        "is_esc":      "Electronic Stability Control",
        "is_adjustable_steering":"Adjustable Steering",
        "is_tpms":     "Tyre Pressure Monitor",
        "is_parking_sensors":"Parking Sensors",
        "is_parking_camera":"Parking Camera",
        "rear_brakes_type":"Rear Brake Type",
        "displacement":"Engine Displacement",
        "cylinder":    "Number of Cylinders",
        "transmission_type":"Transmission Type",
        "gear_box":    "Number of Gears",
        "steering_type":"Steering Type",
        "turning_radius":"Vehicle Turning Radius",
        "length":      "Vehicle Length",
        "width":       "Vehicle Width",
        "height":      "Vehicle Height",
        "gross_weight":"Vehicle Gross Weight",
        "ncap_rating": "NCAP Safety Rating",
        "is_claim":    "Claim Filed Flag",
        "is_brake_assist":"Brake Assist System",
        "is_power_door_locks":"Power Door Locks",
        "is_central_locking":"Central Locking",
        "is_power_steering":"Power Steering",
        "is_front_fog_lights":"Front Fog Lights",
        "is_rear_window_wiper":"Rear Window Wiper",
        "is_rear_window_washer":"Rear Window Washer",
        "is_rear_window_defogger":"Rear Window Defogger",
        "is_driver_seat_height_adjustable":"Driver Seat Height Adjustable",
        "is_day_night_rear_view_mirror":"Day/Night Rear View Mirror",
        "is_ecw":      "Engine Check Warning",
        "is_speed_alert":"Speed Alert System",
    },
    "Petroleum": {
        "work shift":  "Operational Work Shift",
        "type":        "Product / Operation Type",
        "refinery":    "Refinery Facility",
        "origin departure date":"Dispatch Date",
        "origin net weight":"Dispatched Net Weight",
        "destination arrival date":"Arrival Date",
        "destination net weight":"Received Net Weight",
        "country":     "Country",
        "region":      "Geographic Region",
        "oil_import_pct":"Oil Import Dependency (%)",
        "gdp_impact_pct":"GDP Impact (%)",
        "inflation_risk":"Inflation Risk Level",
        "stock_market_change":"Stock Market Change (%)",
        "currency_pressure":"Currency Pressure Index",
        "policy_response":"Government Policy Response",
        "vulnerability":"Economic Vulnerability Score",
        "population_m":"Population (Millions)",
        "date":        "Record Date",
        "brent_usd":   "Brent Crude Price (USD)",
        "wti_usd":     "WTI Crude Price (USD)",
        "brent_change_pct":"Brent Price Change (%)",
        "wti_change_pct":"WTI Price Change (%)",
        "phase":       "Conflict / Market Phase",
        "strait_hormuz":"Strait of Hormuz Status",
        "datetime":    "Measurement Datetime",
        "aep_mw":      "AEP Energy Consumption (MW)",
        "comed_mw":    "ComEd Energy Consumption (MW)",
        "dayton_mw":   "Dayton Energy Consumption (MW)",
        "pjme_mw":     "PJM East Consumption (MW)",
        "pjm_load_mw": "PJM Total Load (MW)",
        "aep_mw":      "AEP Region Load (MW)",
        "region":      "Geographic Region",
        "country":     "Country",
        "state":       "State / Province",
        "city":        "City",
        "month":       "Month",
        "day":         "Day",
        "year":        "Year",
        "avgtemperature":"Average Temperature",
    }
}


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def print_banner():
    banner = r"""
  ╔══════════════════════════════════════════════════════════╗
  ║   Industry-Aware Semantic Column Classifier              ║
  ║   Powered by Ollama + phi3  |  Runs 100% locally         ║
  ╚══════════════════════════════════════════════════════════╝
"""
    print(Fore.CYAN + Style.BRIGHT + banner + Style.RESET_ALL)


def check_ollama(base_url: str, model: str) -> bool:
    print(f"{Fore.YELLOW}[*] Checking Ollama at {base_url} ...{Style.RESET_ALL}")
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        print(f"{Fore.GREEN}[✓] Ollama is running. Available models: {', '.join(models) or 'none'}{Style.RESET_ALL}")
        if not any(model in m for m in models):
            print(f"{Fore.YELLOW}[!] Model '{model}' not found locally.")
            print(f"    Run:  ollama pull {model}{Style.RESET_ALL}")
            return False
        print(f"{Fore.GREEN}[✓] Model '{model}' is ready.{Style.RESET_ALL}")
        return True
    except requests.exceptions.ConnectionError:
        print(f"{Fore.RED}[✗] Cannot connect to Ollama.")
        print(f"    Make sure Ollama is running:  ollama serve{Style.RESET_ALL}")
        return False
    except Exception as e:
        print(f"{Fore.RED}[✗] Unexpected error: {e}{Style.RESET_ALL}")
        return False


def build_prompt(dataset: str, industry: str, columns: list) -> str:
    return f"""You are an enterprise data catalog expert specializing in semantic column classification.

Dataset: {dataset}
Industry: {industry}
Columns: {json.dumps(columns)}

Task: For each column, provide a short industry-specific semantic label (2-5 words) that reflects how this column would be named in a formal {industry} data dictionary.

Industry terminology guide:
- Banking: customers → "Account Holders", transactions → "Financial Transactions", fraud → "Fraudulent Activity"
- Healthcare: customers → "Patients", visits → "Clinical Encounters", doctors → "Attending Physicians"  
- Insurance: customers → "Policyholders", payments → "Premium Payments", claims → "Insurance Claims"
- Petroleum: products → "Hydrocarbon Products", shipments → "Cargo Consignments", workers → "Field Operatives"

Rules:
1. Use {industry}-specific vocabulary
2. Labels must be 2-5 words
3. Return ONLY a valid JSON object, no explanation, no markdown
4. Map every column name exactly as given

Example output format:
{{"column_name": "Semantic Label", "other_col": "Another Label"}}

JSON output:"""


def call_ollama(base_url: str, model: str, prompt: str, timeout: int = REQUEST_TIMEOUT) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 1024,
            "top_p": 0.9,
            "repeat_penalty": 1.1
        }
    }
    r = requests.post(f"{base_url}/api/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json().get("response", "")


def parse_json_response(text: str) -> dict | None:
    # Try direct parse first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Extract JSON object from response
    match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Try to fix common LLM JSON mistakes (trailing commas)
    cleaned = re.sub(r',\s*}', '}', text)
    cleaned = re.sub(r',\s*]', ']', cleaned)
    match = re.search(r'\{[^{}]*\}', cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


def fallback_label(column: str, industry: str) -> str:
    """Rule-based fallback when LLM output can't be parsed."""
    vocab = INDUSTRY_VOCAB.get(industry, {})
    key = column.lower().strip()

    # Exact match
    if key in vocab:
        return vocab[key]

    # Partial match
    for k, v in vocab.items():
        if k in key or key in k:
            return v

    # Generic prettify: snake_case / CamelCase → Title Words
    label = re.sub(r'[_\-]', ' ', column)
    label = re.sub(r'([a-z])([A-Z])', r'\1 \2', label)
    return label.strip().title()


def classify_dataset(dataset: dict, base_url: str, model: str, idx: int, total: int) -> dict:
    name = dataset["dataset"]
    industry = dataset["industry"]
    columns = dataset["columns"]

    short = name.split("/")[-1]
    print(f"\n{Fore.CYAN}[{idx}/{total}] {short}{Style.RESET_ALL}  "
          f"{Fore.MAGENTA}[{industry}]{Style.RESET_ALL}  "
          f"{Style.DIM}({len(columns)} columns){Style.RESET_ALL}")

    classifications = {}
    llm_success = False
    elapsed = 0.0

    try:
        prompt = build_prompt(name, industry, columns)
        t0 = time.time()
        raw = call_ollama(base_url, model, prompt)
        elapsed = round(time.time() - t0, 1)

        parsed = parse_json_response(raw)

        if parsed:
            llm_success = True
            for col in columns:
                label = parsed.get(col) or parsed.get(col.lower()) or parsed.get(col.strip())
                classifications[col] = label if label else fallback_label(col, industry)
            print(f"  {Fore.GREEN}[✓] LLM classified {len(classifications)} columns in {elapsed}s{Style.RESET_ALL}")
        else:
            raise ValueError("Could not parse LLM JSON output")

    except requests.exceptions.Timeout:
        print(f"  {Fore.YELLOW}[!] Timeout after {REQUEST_TIMEOUT}s — using fallback labels{Style.RESET_ALL}")
    except Exception as e:
        print(f"  {Fore.YELLOW}[!] {e} — using fallback labels{Style.RESET_ALL}")

    # Fill any missing columns with fallback
    for col in columns:
        if col not in classifications:
            classifications[col] = fallback_label(col, industry)

    if not llm_success:
        print(f"  {Fore.YELLOW}[~] Fallback labels applied for all {len(columns)} columns{Style.RESET_ALL}")

    # Pretty print column mappings
    for col, label in list(classifications.items())[:5]:
        print(f"      {Style.DIM}{col:<35}{Style.RESET_ALL} → {Fore.WHITE}{label}{Style.RESET_ALL}")
    if len(columns) > 5:
        print(f"      {Style.DIM}... and {len(columns) - 5} more{Style.RESET_ALL}")

    return {
        "dataset": name,
        "industry": industry,
        "classified_by": "phi3-llm" if llm_success else "fallback-rules",
        "elapsed_seconds": elapsed,
        "total_columns": len(columns),
        "column_classifications": classifications
    }


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    # Locate the default data/columns_data.json
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_input = os.path.join(script_dir, "data", "columns_data.json")
    if not os.path.exists(default_input):
        default_input = "columns_data.json"

    parser = argparse.ArgumentParser(
        description="Industry-Aware Semantic Column Classifier using Ollama + phi3"
    )
    parser.add_argument("--input",  default=default_input,
                        help=f"Path to input JSON file (default: {default_input})")
    parser.add_argument("--output", default="classified_output.json",
                        help="Path to output JSON file (default: classified_output.json)")
    parser.add_argument("--model",  default=DEFAULT_MODEL,
                        help=f"Ollama model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--url",    default=OLLAMA_URL,
                        help=f"Ollama base URL (default: {OLLAMA_URL})")
    parser.add_argument("--skip-check", action="store_true",
                        help="Skip Ollama connection check")
    parser.add_argument("--industry", default=None,
                        help="Filter by industry (e.g. Banking, Healthcare)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of datasets to process")
    args = parser.parse_args()

    print_banner()

    # ── Load input data ──────────────────────
    if not os.path.exists(args.input):
        print(f"{Fore.RED}[✗] Input file not found: {args.input}{Style.RESET_ALL}")
        print(f"    Please place columns_data.json in 'data/' or specify the path via --input.{Style.RESET_ALL}")
        sys.exit(1)

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    # ── Filter ───────────────────────────────
    if args.industry:
        data = [d for d in data if d.get("industry","").lower() == args.industry.lower()]
        print(f"{Fore.YELLOW}[~] Filtered to industry '{args.industry}': {len(data)} datasets{Style.RESET_ALL}")

    if args.limit:
        data = data[:args.limit]
        print(f"{Fore.YELLOW}[~] Limited to first {args.limit} datasets{Style.RESET_ALL}")

    # ── Industry summary ─────────────────────
    from collections import Counter
    industry_counts = Counter(d.get("industry", "Unknown") for d in data)
    print(f"\n{Fore.CYAN}Datasets to classify: {len(data)}{Style.RESET_ALL}")
    for ind, count in sorted(industry_counts.items()):
        print(f"  {Fore.MAGENTA}•{Style.RESET_ALL} {ind:<15} {count} datasets")

    # ── Check Ollama ─────────────────────────
    print()
    if not args.skip_check:
        if not check_ollama(args.url, args.model):
            print(f"\n{Fore.RED}Aborting. Fix Ollama connection and try again.{Style.RESET_ALL}")
            sys.exit(1)

    # ── Classify ─────────────────────────────
    print(f"\n{Fore.CYAN}{'─'*60}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}Starting classification with model: {args.model}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'─'*60}{Style.RESET_ALL}")

    results = []
    total = len(data)
    start_time = time.time()

    for i, dataset in enumerate(data, 1):
        result = classify_dataset(dataset, args.url, args.model, i, total)
        results.append(result)

        # Save incrementally after each dataset
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # ── Summary ──────────────────────────────
    total_elapsed = round(time.time() - start_time, 1)
    llm_count  = sum(1 for r in results if r["classified_by"] == "phi3-llm")
    fall_count = sum(1 for r in results if r["classified_by"] == "fallback-rules")
    total_cols = sum(r["total_columns"] for r in results)

    print(f"\n{Fore.CYAN}{'═'*60}{Style.RESET_ALL}")
    print(f"{Fore.GREEN}{Style.BRIGHT}  Classification Complete!{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'─'*60}{Style.RESET_ALL}")
    print(f"  {Fore.WHITE}Datasets classified : {Style.RESET_ALL}{total}")
    print(f"  {Fore.WHITE}Total columns       : {Style.RESET_ALL}{total_cols}")
    print(f"  {Fore.GREEN}LLM classified      : {Style.RESET_ALL}{llm_count}")
    print(f"  {Fore.YELLOW}Fallback used       : {Style.RESET_ALL}{fall_count}")
    print(f"  {Fore.WHITE}Total time          : {Style.RESET_ALL}{total_elapsed}s")
    print(f"  {Fore.WHITE}Output saved to     : {Style.RESET_ALL}{os.path.abspath(args.output)}")
    print(f"{Fore.CYAN}{'═'*60}{Style.RESET_ALL}\n")

    # ── Print sample output ───────────────────
    print(f"{Fore.CYAN}Sample output (first dataset):{Style.RESET_ALL}")
    if results:
        sample = results[0]
        print(f"  Dataset  : {sample['dataset']}")
        print(f"  Industry : {sample['industry']}")
        print(f"  Method   : {sample['classified_by']}")
        print(f"  Columns  :")
        for col, label in list(sample["column_classifications"].items())[:8]:
            print(f"    {Style.DIM}{col:<35}{Style.RESET_ALL} → {Fore.WHITE}{label}{Style.RESET_ALL}")


if __name__ == "__main__":
    main()
