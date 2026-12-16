import re
import json
from pathlib import Path
from collections import defaultdict

# =============== CONFIGURATION ===============

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "workers_info.txt"
OUTPUT_FILE = BASE_DIR / "employee_directory.json"
AUDIT_FILE = BASE_DIR / "extraction_audit.txt"

# =============================================

SKILLS = [
    "Python", "Java", "JavaScript", "TypeScript",
    "C++", "C#", "SQL", "HTML", "CSS",
    "Machine Learning", "Deep Learning",
    "Artificial Intelligence", "Data Science",
    "Data Analytics", "Power BI", "Tableau",
    "AWS", "Azure", "GCP", "Docker",
    "Kubernetes", "TensorFlow", "PyTorch",
    "Pandas", "NumPy", "Scikit-learn",
    "React", "Node.js", "Git", "GitHub",
    "Snowflake", "Databricks", "Apache Spark",
    "Airflow", "ETL", "Flask", "Django",
    "Leadership", "Communication",
    "Project Management", "Agile",
    "Data Engineering", "DevOps"
]

FIELD_PATTERN = re.compile(
    r"^\s*("
    r"Name|Job Title|Designation|Department|Dept|"
    r"Professional Introduction|Short Professional Introduction"
    r"|Short Professional Introduction/Bio|"
    r"Professional Skills|Skills|"
    r"Location|Office Location|Contact|Contact Details|"
    r"Contact Number|Date of Joining|Joining Date|"
    r"Date of Birth|Time Zone|Time Zone Shift"
    r")\s*:\s*(.*)$",
    re.IGNORECASE
)

START_PATTERN = re.compile(
    r"^\s*(Job Title|Designation)\s*:",
    re.IGNORECASE
)

NAME_EXCLUSIONS = {
    "employee details",
    "professional details",
    "personal details",
    "professional introduction",
    "employee information",
    "company information",
    "contact information",
    "technical skills",
    "professional skills",
    "work experience",
    "about me",
    "about us"
}


def read_source():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Source file not found: {INPUT_FILE}"
        )

    return INPUT_FILE.read_text(
        encoding="utf-8"
    )


def split_employee_records(text):

    lines = text.splitlines()

    starts = []

    for index, line in enumerate(lines):

        if START_PATTERN.match(line):
            starts.append(index)

    records = []

    for position, start in enumerate(starts):

        end = (
            starts[position + 1]
            if position + 1 < len(starts)
            else len(lines)
        )

        record_lines = lines[start:end]

        # Include nearby preceding lines for possible name.
        preceding = []

        for previous in reversed(lines[:start]):

            if previous.strip():
                preceding.append(previous.strip())

            if len(preceding) == 4:
                break

        records.append({
            "lines": record_lines,
            "preceding": preceding
        })

    return records


def get_fields(lines):

    fields = defaultdict(list)

    for line in lines:

        match = FIELD_PATTERN.match(line)

        if match:

            label = match.group(1).lower()
            value = match.group(2).strip()

            fields[label].append(value)

    return fields


def get_field(fields, *names):

    for name in names:

        values = fields.get(name.lower(), [])

        for value in values:

            if value:
                return value

    return ""


def valid_name(candidate):

    candidate = candidate.strip()

    if not candidate:
        return False

    if candidate.casefold() in NAME_EXCLUSIONS:
        return False

    if ":" in candidate or any(char.isdigit() for char in candidate):
        return False

    words = candidate.split()

    if not 2 <= len(words) <= 4:
        return False

    return all(
        re.fullmatch(
            r"[A-Z][a-zA-Z'-]*",
            word
        )
        for word in words
    )


def extract_name(fields, preceding):

    # First preference: explicitly labelled name
    name = get_field(fields, "name")

    if name:
        return name

    # Otherwise inspect nearby preceding lines
    for line in preceding:

        candidate = line.strip()

        if valid_name(candidate):
            return candidate

    return ""


def extract_skills(text):

    found = []

    for skill in SKILLS:

        pattern = (
            r"(?<![A-Za-z0-9+#])"
            + re.escape(skill)
            + r"(?![A-Za-z0-9+#])"
        )

        if re.search(pattern, text, re.IGNORECASE):
            found.append(skill)

    return found


def extract_introduction(lines, fields):

    # Prefer explicitly labelled introduction.
    intro_labels = [
        "professional introduction",
        "short professional introduction",
        "short professional introduction/bio"
    ]

    for label in intro_labels:

        for index, line in enumerate(lines):

            match = FIELD_PATTERN.match(line)

            if match and match.group(1).lower() == label:

                parts = []

                if match.group(2).strip():
                    parts.append(match.group(2).strip())

                # Collect following lines until another field.
                for next_line in lines[index + 1:]:

                    if FIELD_PATTERN.match(next_line):
                        break

                    if next_line.strip():
                        parts.append(next_line.strip())

                if parts:
                    return " ".join(parts)

    # Fallback: collect descriptive, unlabeled lines.
    descriptions = []

    for line in lines:

        line = line.strip()

        if not line:
            continue

        if FIELD_PATTERN.match(line):
            continue

        if len(line.split()) >= 8:
            descriptions.append(line)

    return " ".join(descriptions)


def process_record(record):

    lines = record["lines"]
    fields = get_fields(lines)

    full_text = "\n".join(lines)

    name = extract_name(
        fields,
        record["preceding"]
    )

    designation = get_field(
        fields,
        "job title",
        "designation"
    )

    department = get_field(
        fields,
        "department",
        "dept"
    )

    skills = extract_skills(full_text)

    introduction = extract_introduction(
        lines,
        fields
    )

    return {
        "name": name,
        "designation": designation,
        "department": department,
        "skills": skills,
        "professional_introduction": introduction
    }


def merge_duplicates(employees):

    merged = {}

    for employee in employees:

        name = employee["name"].strip()

        # Do not merge records with unknown identities.
        if not name:
            continue

        key = name.casefold()

        if key not in merged:
            merged[key] = employee.copy()
            continue

        existing = merged[key]

        for field in [
            "designation",
            "department",
            "professional_introduction"
        ]:

            if not existing[field]:
                existing[field] = employee[field]

        existing["skills"] = list(dict.fromkeys(
            existing["skills"] + employee["skills"]
        ))

    # Preserve unidentified records separately.
    unidentified = [
        employee
        for employee in employees
        if not employee["name"].strip()
    ]

    return list(merged.values()) + unidentified


def save_output(employees):

    output = {
        "employee_directory": employees
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    identified = sum(
        bool(employee["name"])
        for employee in employees
    )

    missing = len(employees) - identified

    with open(
        AUDIT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("========== EXTRACTION AUDIT ==========\n\n")

        file.write(f"Total output records: {len(employees)}\n")
        file.write(f"Identified names: {identified}\n")
        file.write(f"Missing names: {missing}\n")

        file.write("\n========== RECORD DETAILS ==========\n")

        for index, employee in enumerate(employees, 1):

            file.write(
                f"\nRecord {index}\n"
                f"Name: {employee['name'] or 'MISSING'}\n"
                f"Designation: {employee['designation']}\n"
                f"Department: {employee['department']}\n"
                f"Skills found: {len(employee['skills'])}\n"
                f"Introduction found: "
                f"{bool(employee['professional_introduction'])}\n"
            )

    print("\n========== EXTRACTION RESULTS ==========")

    print("Total output records:", len(employees))
    print("Identified names:", identified)
    print("Missing names:", missing)

    print("\nGenerated files:")
    print(OUTPUT_FILE)
    print(AUDIT_FILE)


def main():

    print("Reading company data...")

    text = read_source()

    print("Detecting employee profile boundaries...")

    records = split_employee_records(text)

    print("Detected profile boundaries:", len(records))

    print("Extracting employee information...")

    employees = [
        process_record(record)
        for record in records
    ]

    print("Merging duplicate employee names...")

    employees = merge_duplicates(employees)

    save_output(employees)

    print("\nExtraction completed!")


if __name__ == "__main__":
    main()
