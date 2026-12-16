
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Source files
FILES = {
    "company_profile": DATA_DIR / "company_profile.json",
    "holiday_calendars": DATA_DIR / "holiday_calendars.json",
    "job_descriptions": DATA_DIR / "job_descriptions.json",
    "work_shifts": DATA_DIR / "work_shifts.json",
}

TEXT_FILE = DATA_DIR / "cn_data.txt"
OUTPUT_FILE = DATA_DIR / "company_data.json"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    print("Starting complete CloudNexus data merge...")

    # Load all structured data
    company_profile = load_json(FILES["company_profile"])
    holiday_data = load_json(FILES["holiday_calendars"])
    job_data = load_json(FILES["job_descriptions"])
    shift_data = load_json(FILES["work_shifts"])

    # Validate expected structures
    if not isinstance(company_profile, dict):
        raise ValueError("company_profile.json must contain a JSON object")

    if not isinstance(holiday_data, list):
        raise ValueError("holiday_calendars.json must contain a JSON array")

    if not isinstance(job_data.get("job_descriptions"), list):
        raise ValueError("Invalid job_descriptions.json structure")

    if not isinstance(shift_data.get("work_shifts"), list):
        raise ValueError("Invalid work_shifts.json structure")

    # Load original company text if available
    company_information = ""

    if TEXT_FILE.exists():
        company_information = TEXT_FILE.read_text(
            encoding="utf-8"
        ).strip()

    # Combine everything
    company_data = {
        "company_profile": company_profile,
        "company_information": company_information,
        "holiday_calendars": holiday_data,
        "job_descriptions": job_data["job_descriptions"],
        "work_shifts": shift_data["work_shifts"],
        "source_documents": [
            {
                "source_file": "company_profile.json",
                "content": json.dumps(company_profile, ensure_ascii=False)
            },
            {
                "source_file": "cn_data.txt",
                "content": company_information
            },
            {
                "source_file": "holiday_calendars.json",
                "content": json.dumps(holiday_data, ensure_ascii=False)
            },
            {
                "source_file": "job_descriptions.json",
                "content": json.dumps(job_data, ensure_ascii=False)
            },
            {
                "source_file": "work_shifts.json",
                "content": json.dumps(shift_data, ensure_ascii=False)
            }
        ]
    }

    # Write final knowledge base
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            company_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Verify generated JSON
    with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
        verified_data = json.load(file)

    print("\nCloudNexus data merged successfully!")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Company profile sections: {len(company_profile)}")
    print(f"Holiday years: {len(holiday_data)}")
    print(f"Job descriptions: {len(verified_data['job_descriptions'])}")
    print(f"Work shifts: {len(verified_data['work_shifts'])}")
    print(f"Source documents: {len(verified_data['source_documents'])}")
    print("JSON validation: PASSED")


if __name__ == "__main__":
    main()
