import os
import zipfile
import json
import shutil
import csv
datasets = [
    {"name": "willianoliveiragibin/healthcare-insurance", "industry": "Insurance"},
    {"name": "simranjain17/insurance", "industry": "Insurance"},
    {"name": "prasad22/healthcare-dataset", "industry": "Healthcare"},
    {"name": "wajahat1064/healthcare-appointment-dataset", "industry": "Healthcare"},
    {"name": "mahdieh002/petroleum-transportation", "industry": "Petroleum"},
    {"name": "zkskhurram/global-petrol-prices-impact-of-2026-us-iran-war", "industry": "Petroleum"},
    {"name": "litvinenko630/insurance-claims", "industry": "Insurance"},
    {"name": "shivamb/vehicle-claim-fraud-detection", "industry": "Insurance"},
    {"name": "thedevastator/insurance-claim-analysis-demographic-and-health", "industry": "Insurance"},
    {"name": "samialyasin/insurance-data-personal-auto-line-of-business", "industry": "Insurance"},
    {"name": "muqaddasejaz/healthcare-insurance-datasets", "industry": "Insurance"},
    {"name": "anmolkumar/health-insurance-cross-sell-prediction", "industry": "Insurance"},
    {"name": "teertha/ushealthinsurancedataset", "industry": "Insurance"},
    {"name": "rajusankar/vehicle-insurance-fraud-detection", "industry": "Insurance"},
    {"name": "ifteshanajnin/carinsuranceclaimprediction-classification", "industry": "Insurance"},
    {"name": "mirichoi0218/insurance", "industry": "Insurance"},
    {"name": "aonria/synthetic-insurance-claims-fraud-data", "industry": "Insurance"},
    {"name": "alexteboul/insurance-claims-fraud-data", "industry": "Insurance"},
    {"name": "rahulvyasm/medical-insurance-cost-prediction", "industry": "Insurance"},
    {"name": "yahyaashraf/insurance-dataset", "industry": "Insurance"},
    {"name": "mahdavi1202/insurance-claims", "industry": "Insurance"},
    {"name": "prasad22/healthcare-dataset", "industry": "Healthcare"},
    {"name": "kanakbaghel/hospital-patient-records-dataset", "industry": "Healthcare"},
    {"name": "vaidheeshwaran/health-care-dataset", "industry": "Healthcare"},
    {"name": "uom190346a/diabetes-dataset", "industry": "Healthcare"},
    {"name": "mathchi/diabetes-data-set", "industry": "Healthcare"},
    {"name": "imtkaggleteam/medical-insurance", "industry": "Healthcare"},
    {"name": "thedevastator/prediction-of-heart-disease-health-indicators", "industry": "Healthcare"},
    {"name": "fedesoriano/stroke-prediction-dataset", "industry": "Healthcare"},
    {"name": "bhavikjikadara/medical-cost-prediction-dataset", "industry": "Healthcare"},
    {"name": "eduardo4jesus/fraudulent-health-insurance-claims", "industry": "Healthcare"},
    {"name": "nareshbhat/health-care-data-set-on-heart-attack-possibility", "industry": "Healthcare"},
    {"name": "robikscube/hourly-energy-consumption", "industry": "Petroleum"},
    {"name": "mhdzahier/travel-times", "industry": "Petroleum"},
    {"name": "shivamb/oil-and-gas-production", "industry": "Petroleum"},
    {"name": "texasinstruments/refinery-production-data", "industry": "Petroleum"},
    {"name": "kmader/fuel-consumption-ratings", "industry": "Petroleum"},
    {"name": "promptcloud/oil-prices-dataset", "industry": "Petroleum"},
    {"name": "dasmehdixtr/natural-gas-prices", "industry": "Petroleum"},
    {"name": "gpreda/oil-price-prediction-dataset", "industry": "Petroleum"},
    {"name": "ahmedkallam/oil-and-gas-wells", "industry": "Petroleum"},
    {"name": "pythonafroz/worldwide-petroleum-data", "industry": "Petroleum"},
    {"name": "caitlynrussell/oil-spill-dataset", "industry": "Petroleum"},
    {"name": "sohier/crude-oil-price-history", "industry": "Petroleum"},
    {"name": "yashsawarn/oil-gas-production-dataset", "industry": "Petroleum"},
    {"name": "sudalairajkumar/daily-temperature-of-major-cities", "industry": "Petroleum"},
    {"name": "mruanova/oil-production-and-consumption-data", "industry": "Petroleum"}
]

# Try to find columns_data.json in 'data' directory relative to script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
output_file = os.path.abspath(os.path.join(script_dir, "..", "data", "columns_data.json"))

# General column filter
def is_meaningful(col):
    col = str(col).lower().strip()
    if "unnamed" in col: return False
    if col == "": return False
    if len(col) <= 3 and col[0].isalpha() and col[1:].isdigit(): return False
    return True

# Load existing data
if os.path.exists(output_file):
    with open(output_file, "r") as f:
        final_data = json.load(f)
else:
    final_data = []

existing_datasets = [d["dataset"] for d in final_data]

for ds in datasets:
    name = ds["name"]
    industry = ds["industry"]
    
    if name in existing_datasets:
        print(f"Skipping {name}, already in columns_data.json")
        continue

    print(f"\nProcessing: {name}")

    before_files = set(os.listdir())

    # Download dataset
    result = os.system(f"kaggle datasets download -d {name}")
    if result != 0:
        print(f"Download failed for {name}, skipping...")
        continue

    after_files = set(os.listdir())
    new_files = after_files - before_files

    zip_files = [f for f in new_files if f.endswith(".zip")]

    if not zip_files:
        print(f"No zip found for {name}, skipping...")
        continue

    zip_file = zip_files[0]
    extract_folder = name.split("/")[-1]

    try:
        os.makedirs(extract_folder, exist_ok=True)

        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(extract_folder)

        print("Files inside:", os.listdir(extract_folder))

        for file in os.listdir(extract_folder):
            filepath = os.path.join(extract_folder, file)

            try:
                if file.endswith((".csv", ".data", ".txt")):
                    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                        reader = csv.reader(f)
                        cols = next(reader, [])
                elif file.endswith((".xlsx", ".xls")):
                    # Skipping excel files to avoid pandas dependency for now
                    cols = []
                else:
                    continue

                cols = [str(col).replace('"', '').strip() for col in cols]
                cols = [col for col in cols if is_meaningful(col)]

                if len(cols) == 0:
                    continue

                entry = {
                    "dataset": name,
                    "industry": industry,
                    "columns": cols
                }

                if entry not in final_data:
                    final_data.append(entry)
                    with open(output_file, "w") as f:
                        json.dump(final_data, f, indent=4)
                    print(f"Saved columns from {file}")

            except Exception as e:
                print(f"Error reading {file}: {e}")

    finally:
        if os.path.exists(zip_file):
            os.remove(zip_file)
        if os.path.exists(extract_folder):
            shutil.rmtree(extract_folder)

print("\n✅ All new data saved to columns_data.json")
