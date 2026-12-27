
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
NER_DIR = BASE_DIR / "ner"

REAL_FILE = NER_DIR / "normalized_data.json"
SYNTHETIC_FILE = NER_DIR /"synthetic_audio_annotations.json"
OUTPUT_FILE = NER_DIR / "combined_data.json"

with open(REAL_FILE, "r", encoding="utf-8") as f:
    real_data = json.load(f)

with open(SYNTHETIC_FILE, "r", encoding="utf-8") as f:
    synthetic_data = json.load(f)

# Mark the origin of each sample
for item in real_data:
    item["source"] = "real"

for item in synthetic_data:
    item["source"] = "synthetic_tts"

# Combine
combined_data = real_data + synthetic_data

# Check duplicate transcripts
transcripts = [item["text"].strip().lower() for item in combined_data]
duplicate_count = len(transcripts) - len(set(transcripts))

# Source distribution
source_counts = Counter(item["source"] for item in combined_data)

# Save
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(combined_data, f, indent=4, ensure_ascii=False)

print("=" * 45)
print("DATASET COMBINATION REPORT")
print("=" * 45)

print("Real samples:", len(real_data))
print("Synthetic samples:", len(synthetic_data))
print("Combined samples:", len(combined_data))
print("Duplicate transcripts:", duplicate_count)

print("\nSource distribution:")
for source, count in source_counts.items():
    print(source, count)

print("\nSaved to:", OUTPUT_FILE)
