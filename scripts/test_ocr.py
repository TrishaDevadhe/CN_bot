
import json
from pathlib import Path
import pytesseract
from PIL import Image

# Tesseract installation
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "screenshots"
# Read company TXT file
txt_path = DATA_DIR / "cn_data.txt"
company_text = txt_path.read_text(encoding="utf-8")
# Extract text from screenshots
screenshots = []

for image_path in sorted(IMAGE_DIR.iterdir()):

    if image_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:

        print("Processing:", image_path.name)

        with Image.open(image_path) as image:
            extracted_text = pytesseract.image_to_string(
                image,
                config="--psm 6"
            )

        screenshots.append({
            "source_file": image_path.name,
            "extracted_text": extracted_text.strip()
        })

# Prepare JSON data
company_data = {
    "company_information": {
        "source_file": "cn_data.txt",
        "content": company_text
    },
    "screenshots": screenshots
}

# Save JSON file
output_path = DATA_DIR / "company_data_raw.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(company_data, file, indent=4, ensure_ascii=False)

print("\nJSON file created successfully!")
print("Total screenshots:", len(screenshots))
print("Saved location:", output_path)
