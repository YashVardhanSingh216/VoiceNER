
import json
import re
from pathlib import Path
from collections import Counter

# Project paths
BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR / "annotated_data.json"

VALID_LABELS = {
    "PERSON",
    "LOCATION",
    "ORG",
    "OCCUPATION",
    "DEGREE",
    "INSTITUTION",
    "SKILLS"
}

# Load annotations
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

if not isinstance(data, list):
    raise ValueError("Expected a list of annotation records.")

print("=" * 45)
print("       DATASET VALIDATION REPORT")
print("=" * 45)

print(f"\nTotal transcript entries: {len(data)}")

# Find all audio files recursively
audio_files = {
    p.name for p in BASE_DIR.rglob("*.wav")
}

annotated_files = set()
missing_transcripts = []
invalid_labels = []
missing_entities = []
missing_audio = []
duplicate_texts = []

all_labels = Counter()
text_counts = Counter()

for entry in data:

    audio_file = entry.get("audio_file")
    text = entry.get("text", "")
    entities = entry.get("entities", [])

    if audio_file:
        annotated_files.add(audio_file)

        if audio_file not in audio_files:
            missing_audio.append(audio_file)

    if not text.strip():
        missing_transcripts.append(audio_file)

    normalized_text = re.sub(
        r"[^\w\s]", "", text.lower()
    )
    text_counts[normalized_text] += 1

    for entity in entities:

        entity_text = entity.get("text", "")
        label = entity.get("label", "")

        if label not in VALID_LABELS:
            invalid_labels.append(
                (audio_file, entity_text, label)
            )
            continue

        all_labels[label] += 1

        if not entity_text:
            missing_entities.append(audio_file)
            continue

        # Verify entity exists in transcript
        if entity_text.lower() not in text.lower():
            missing_entities.append(
                (audio_file, entity_text)
            )

# Find duplicate transcripts
for text, count in text_counts.items():
    if text and count > 1:
        duplicate_texts.append((text, count))

# Missing annotations for existing audio files
unannotated_files = audio_files - annotated_files

print("\n--- Audio Validation ---")
print("Audio files found:", len(audio_files))
print("Missing audio files:", len(missing_audio))
print("Unannotated audio files:", len(unannotated_files))

print("\n--- Transcript Validation ---")
print("Empty transcripts:", len(missing_transcripts))
print("Duplicate transcripts:", len(duplicate_texts))

print("\n--- Entity Validation ---")
print("Invalid labels:", len(invalid_labels))
print("Missing/incorrect entities:", len(missing_entities))

print("\n--- Entity Distribution ---")
for label in sorted(VALID_LABELS):
    print(f"{label}: {all_labels[label]}")

print("\n--- Problems ---")
print("Missing audio:", missing_audio)
print("Unannotated audio:", sorted(unannotated_files))
print("Empty transcripts:", missing_transcripts)
print("Invalid labels:", invalid_labels)
print("Incorrect entities:", missing_entities)
print("Duplicate transcripts:", duplicate_texts)

print("\n" + "=" * 45)
print("       VALIDATION COMPLETED")
print("=" * 45)
