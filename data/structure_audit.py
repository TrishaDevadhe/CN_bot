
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

label_counts = Counter()

print("========== STRUCTURE AUDIT ==========\n")

for index, paragraph in enumerate(paragraphs, start=1):

    lines = [
        line.strip()
        for line in paragraph.splitlines()
        if line.strip()
    ]

    labels = []

    for line in lines:

        match = re.match(
            r"^([A-Za-z][A-Za-z /&()_-]{1,35})\s*:",
            line
        )

        if match:
            label = match.group(1).strip()
            labels.append(label)
            label_counts[label.lower()] += 1

    # Print structure only, never actual content
    print(
        f"Paragraph {index}: "
        f"{len(lines)} lines | "
        f"{len(paragraph.split())} words | "
        f"Labels: {labels if labels else 'No labeled fields'}"
    )

print("\n========== MOST COMMON FIELD LABELS ==========")

for label, count in label_counts.most_common():
    print(f"{label}: {count}")

print("\n========== AUDIT COMPLETED ==========")
