
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract
from pathlib import Path

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

IMAGE_DIR = Path("data/screenshots")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for image_path in IMAGE_DIR.glob("holidays_*.png"):
    print(f"\nProcessing: {image_path.name}")
    image = Image.open(image_path).convert("L")
    # Increase image resolution
    image = image.resize(
        (image.width * 3, image.height * 3),
        Image.Resampling.LANCZOS
    )
    # Improve contrast and sharpen text
    image = ImageEnhance.Contrast(image).enhance(2.5)
    image = image.filter(ImageFilter.SHARPEN)
    # Save processed image
    processed_path = OUTPUT_DIR / image_path.name
    image.save(processed_path)
    # Extract text using different page segmentation
    extracted_text = pytesseract.image_to_string(
        image,
        config="--oem 3 --psm 6"
    )
    print("\nEXTRACTED TEXT")
    print("=" * 50)
    print(extracted_text)

    # Save OCR output
    text_path = OUTPUT_DIR / f"{image_path.stem}.txt"
    text_path.write_text(extracted_text, encoding="utf-8")

print("\nOCR processing completed!")
