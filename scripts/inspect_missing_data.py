
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"

# Read original text
text = (DATA / "cn_data.txt").read_text(encoding="utf-8")
paragraphs = re.split(r"\n\s*\n", text)

# Load structured JSON files (excluding merged duplicate)
files = [
    "company_profile.json",
    "job_descriptions.json",
    "work_shifts.json",
    "holiday_calendars.json"
]

print("\n========== JSON STRUCTURE ==========")

for filename in files:
    path = DATA / filename

    if not path.exists():
        continue

    with open(path, encoding="utf-8") as f:
        content = json.load(f)

    print(f"\n{filename}")

    if isinstance(content, dict):
        print("Top-level keys:", list(content.keys()))

        # Find employee-related field names
        def inspect_keys(obj, prefix=""):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    full_key = f"{prefix}.{key}" if prefix else key

                    if re.search(
                        r"employee|staff|people|team|member|person",
                        key,
                        re.I
                    ):
                        print("Related field:", full_key)

                    inspect_keys(value, full_key)

            elif isinstance(obj, list):
                for item in obj:
                    inspect_keys(item, prefix)

        inspect_keys(content)

    elif isinstance(content, list):
        print("List records:", len(content))

print("\n========== ORIGINAL TEXT ==========")

keywords = [
    "employee", "team member", "designation",
    "developer", "manager", "director",
    "founder", "staff", "people"
]

for number, paragraph in enumerate(paragraphs, 1):
    if any(k in paragraph.lower() for k in keywords):
        preview = re.sub(r"\s+", " ", paragraph).strip()
        print(f"\nParagraph {number}:")
        print(preview[:250])

print("\n========== INSPECTION COMPLETED ==========")
