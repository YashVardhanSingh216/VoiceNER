
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR.parent / "audio"

INPUT_FILE = BASE_DIR / "annotated_data.json"
OUTPUT_FILE = BASE_DIR / "normalized_data.json"

ALLOWED_LABELS = {
    "PERSON",
    "LOCATION",
    "ORG",
    "OCCUPATION",
    "DEGREE",
    "INSTITUTION",
    "SKILLS"
}

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

normalized_data = []

conversion_errors = []
offset_errors = []
missing_audio = []
invalid_labels = []

for entry in data:
    audio_name = entry.get("audio") or entry.get("audio_file")
    sentence = entry.get("text", "")
    entities = entry.get("entities", [])

    if not audio_name:
        conversion_errors.append("Missing audio filename")
        continue

    normalized_entities = []
    cursor = 0

    for entity in entities:
        label = entity.get("label")

        if label not in ALLOWED_LABELS:
            invalid_labels.append((audio_name, label))
            continue

        # Format 1: Already has character offsets
        if "start" in entity and "end" in entity:
            start = entity["start"]
            end = entity["end"]

            if (
                not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end <= start
                or end > len(sentence)
            ):
                offset_errors.append((audio_name, entity))
                continue

            entity_text = sentence[start:end]

        # Format 2: Has entity text and label
        elif "text" in entity:
            entity_text = entity["text"]

            if not entity_text:
                conversion_errors.append((audio_name, entity))
                continue

            # Find the next occurrence, ignoring case
            start = sentence.lower().find(
                entity_text.lower(), cursor
            )

            # If not found after cursor, search from beginning
            if start == -1:
                start = sentence.lower().find(
                    entity_text.lower()
                )

            if start == -1:
                conversion_errors.append((audio_name, entity))
                continue

            end = start + len(entity_text)
            cursor = end

        else:
            conversion_errors.append((audio_name, entity))
            continue

        normalized_entities.append({
            "start": start,
            "end": end,
            "label": label
        })

    # Check audio file existence
    if not (AUDIO_DIR / audio_name).exists():
        missing_audio.append(audio_name)

    normalized_data.append({
        "audio": audio_name,
        "text": sentence,
        "entities": normalized_entities
    })

# Save standardized dataset
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(
        normalized_data,
        f,
        indent=2,
        ensure_ascii=False
    )

print("=" * 50)
print("DATASET STANDARDIZATION REPORT")
print("=" * 50)

print("Original entries:", len(data))
print("Normalized entries:", len(normalized_data))
print("Output file:", OUTPUT_FILE)

print("\nConversion errors:", len(conversion_errors))
for error in conversion_errors[:10]:
    print(error)

print("\nInvalid labels:", len(invalid_labels))
for error in invalid_labels[:10]:
    print(error)

print("\nIncorrect existing offsets:", len(offset_errors))
for error in offset_errors[:10]:
    print(error)

print("\nMissing audio files:", len(missing_audio))
for filename in missing_audio:
    print(filename)

print("\nStandardization completed.")
