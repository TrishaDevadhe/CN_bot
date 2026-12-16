
from pathlib import Path
import re
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent
FILE = BASE_DIR / "workers_info.txt"

text = FILE.read_text(encoding="utf-8")

paragraphs = [
    p.strip()
    for p in re.split(r"\n\s*\n", text)
    if p.strip()
]

print("========== PARAGRAPH ANALYSIS ==========")

lengths = [len(p) for p in paragraphs]

print("Total paragraphs:", len(paragraphs))
print("Shortest paragraph:", min(lengths))
print("Longest paragraph:", max(lengths))
print("Average paragraph length:", round(sum(lengths)/len(lengths), 2))

print("\n========== PARAGRAPH SIZE DISTRIBUTION ==========")

ranges = {
    "1-50": 0,
    "51-100": 0,
    "101-250": 0,
    "251-500": 0,
    "501+": 0
}

for length in lengths:
    if length <= 50:
        ranges["1-50"] += 1
    elif length <= 100:
        ranges["51-100"] += 1
    elif length <= 250:
        ranges["101-250"] += 1
    elif length <= 500:
        ranges["251-500"] += 1
    else:
        ranges["501+"] += 1

for key, value in ranges.items():
    print(key, ":", value)

print("\n========== FIELD LABEL COUNTS ==========")

labels = [
    "Name", "Designation", "Department",
    "Skills", "Experience", "Email",
    "Phone", "Role", "Education",
    "Location", "Profile", "About"
]

for label in labels:
    count = len(re.findall(
        rf"\b{re.escape(label)}\b",
        text,
        re.IGNORECASE
    ))
    print(f"{label}: {count}")

print("\n========== PARAGRAPH FORMAT TYPES ==========")

formats = Counter()

for p in paragraphs:
    if ":" in p:
        formats["Contains colon"] += 1
    if "-" in p:
        formats["Contains hyphen"] += 1
    if len(p.splitlines()) == 1:
        formats["Single line"] += 1
    if len(p.splitlines()) > 1:
        formats["Multiple lines"] += 1

for key, value in formats.items():
    print(key, ":", value)

print("\n========== AUDIT COMPLETED ==========")
