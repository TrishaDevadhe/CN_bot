
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

TXT_FILE = DATA_DIR / "cn_data.txt"

JSON_FILES = [
    "company_profile.json",
    "holiday_calendars.json",
    "job_descriptions.json",
    "work_shifts.json",
    "company_data.json"
]

# Load original text
text = TXT_FILE.read_text(encoding="utf-8")

# Load all JSON data
json_content = {}

for filename in JSON_FILES:
    path = DATA_DIR / filename

    if path.exists():
        with open(path, encoding="utf-8") as f:
            json_content[filename] = json.load(f)

# Combine JSON content for comparison
combined_json = json.dumps(
    json_content,
    ensure_ascii=False
).lower()

# Normalize text for comparison
def normalize(value):
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


normalized_json = normalize(combined_json)

# Identify potentially important paragraphs
paragraphs = re.split(r"\n\s*\n", text)

employee_keywords = [
    "employee", "team member", "our team",
    "working at", "designation", "developer",
    "manager", "director", "hr", "founder",
    "people", "staff"
]

holiday_keywords = [
    "holiday", "mandatory", "optional",
    "2025", "2026", "2027"
]

print("\n========== COMPANY DATA AUDIT ==========")

print("\n1. SOURCE FILE")
print("Original text paragraphs:", len(paragraphs))
print("Original text characters:", len(text))

print("\n2. JSON FILES")

for filename, data in json_content.items():
    print(f"{filename}: LOADED")

print("\n3. EMPLOYEE INFORMATION CHECK")

employee_paragraphs = 0
employee_missing = 0

for i, paragraph in enumerate(paragraphs, 1):
    if any(word in paragraph.lower() for word in employee_keywords):
        employee_paragraphs += 1

        normalized_paragraph = normalize(paragraph)

        if len(normalized_paragraph) > 20:
            if normalized_paragraph not in normalized_json:
                employee_missing += 1
                print(f"Potentially missing employee section: Paragraph {i}")

print("Employee-related paragraphs:", employee_paragraphs)
print("Potentially missing:", employee_missing)

print("\n4. HOLIDAY YEAR CHECK")

for year in ["2025", "2026", "2027"]:
    source_count = text.count(year)
    json_count = combined_json.count(year)

    print(f"\nYear: {year}")
    print("Occurrences in original text:", source_count)
    print("Occurrences in JSON:", json_count)

print("\n5. HOLIDAY CALENDAR STRUCTURE")

calendar = json_content.get("holiday_calendars.json", [])

if isinstance(calendar, list):
    for item in calendar:
        print(
            "Year:", item.get("year"),
            "| Mandatory:", len(item.get("mandatory_holidays", [])),
            "| Optional:", len(item.get("optional_holidays", []))
        )

print("\n========== AUDIT COMPLETED ==========")
print("This is a preliminary comparison, not proof of completeness.")
