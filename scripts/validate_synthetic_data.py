
import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ANNOTATION_FILE = (
    BASE_DIR / "ner" / "synthetic_audio_annotations.json"
)

AUDIO_DIR = BASE_DIR / "audio"/"synthetic_audio"

with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    synthetic_data = json.load(f)

label_counts = Counter()
errors = []

for i, item in enumerate(synthetic_data):
    text = item["text"]

    # Check corresponding audio file
    audio_path = AUDIO_DIR / item["audio"]

    if not audio_path.exists():
        errors.append(f"Missing audio: {item['audio']}")

    for entity in item["entities"]:
        start = entity["start"]
        end = entity["end"]
        label = entity["label"]

        extracted = text[start:end]

        if not extracted:
            errors.append(f"Empty entity span in record {i}")

        if label not in {
            "PERSON", "LOCATION", "ORG",
            "OCCUPATION", "DEGREE",
            "INSTITUTION", "SKILLS"
        }:
            errors.append(f"Invalid label: {label}")

        label_counts[label] += 1

print("=" * 45)
print("SYNTHETIC DATA VALIDATION")
print("=" * 45)

print("Total samples:", len(synthetic_data))
print("Total entities:", sum(label_counts.values()))
print("Validation errors:", len(errors))

print("\nENTITY DISTRIBUTION")

for label, count in sorted(label_counts.items()):
    print(f"{label}: {count}")

if errors:
    print("\nERRORS:")
    for error in errors[:20]:
        print(error)
else:
    print("\nAll checks passed!")
