
import json
from pathlib import Path
# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

RAW_FILE = DATA_DIR / "company_data_raw.json"
OUTPUT_FILE = DATA_DIR / "company_data.json"

# Check raw JSON file
if not RAW_FILE.exists():
    raise FileNotFoundError(
        "company_data_raw.json not found. Run the OCR script first."
    )

# Load extracted information
with open(RAW_FILE, "r", encoding="utf-8") as file:
    raw_data = json.load(file)

# Initialize final JSON structure
company_data = {
    "company_information": {
        "source_file": "cn_data.txt",
        "content": raw_data["company_information"]["content"]
    },
    "holiday_calendars": {},
    "job_descriptions": {},
    "work_shifts": [],
    "source_documents": []
}

# Categorize extracted screenshots
for screenshot in raw_data["screenshots"]:

    filename = screenshot["source_file"]
    extracted_text = screenshot["extracted_text"]

    document = {
        "source_file": filename,
        "raw_text": extracted_text
    }

    filename_lower = filename.lower()

    if filename_lower.startswith("holidays_"):
        year = filename_lower.replace(
            "holidays_", ""
        ).replace(".png", "").replace(".jpg", "").replace(".jpeg", "")

        company_data["holiday_calendars"][year] = {
            "year": int(year),
            "mandatory_holidays": [],
            "optional_holidays": [],
            "raw_text": extracted_text,
            "source_file": filename
        }

    elif filename_lower.startswith("jd_dev"):
        developer = filename_lower.split(".")[0]

        company_data["job_descriptions"][developer] = {
            "raw_text": extracted_text,
            "skills": {},
            "source_file": filename
        }

    elif "workshift" in filename_lower:
        company_data["work_shifts"].append(document)

    # Preserve every original screenshot
    company_data["source_documents"].append(document)

# Save final JSON
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        company_data,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Company JSON created successfully!")
print("Output:", OUTPUT_FILE)
print("Holiday calendars:", len(company_data["holiday_calendars"]))
print("Job descriptions:", len(company_data["job_descriptions"]))
print("Work shifts:", len(company_data["work_shifts"]))
