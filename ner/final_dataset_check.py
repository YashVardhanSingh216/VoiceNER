
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR.parent / "audio"
JSON_PATH = BASE_DIR / "normalized_data.json"

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

label_counts = Counter()
errors = []
duplicate_transcripts = defaultdict(list)
overlaps = []

for index, entry in enumerate(data):
    audio = entry["audio"]
    text = entry["text"]
    entities = entry["entities"]

    # Check audio existence
    if not (AUDIO_DIR / audio).exists():
        errors.append(f"{audio}: audio file missing")

    # Group duplicate transcripts
    normalized_text = re.sub(
        r"\s+", " ", text.lower()
    ).strip()

    duplicate_transcripts[normalized_text].append(audio)

    previous_spans = []

    for entity in entities:
        start = entity["start"]
        end = entity["end"]
        label = entity["label"]

        # Validate offsets
        if not (0 <= start < end <= len(text)):
            errors.append(
                f"{audio}: invalid offsets {start}-{end}"
            )
            continue

        extracted_text = text[start:end]

        if not extracted_text.strip():
            errors.append(
                f"{audio}: empty entity span"
            )

        if label not in {
            "PERSON", "LOCATION", "ORG",
            "OCCUPATION", "DEGREE",
            "INSTITUTION", "SKILLS"
        }:
            errors.append(
                f"{audio}: invalid label {label}"
            )

        label_counts[label] += 1

        # Check overlapping annotations
        for old_start, old_end in previous_spans:
            if start < old_end and end > old_start:
                overlaps.append(
                    (audio, old_start, old_end, start, end)
                )

        previous_spans.append((start, end))

print("=" * 55)
print("FINAL DATASET VALIDATION")
print("=" * 55)

print("Total entries:", len(data))
print("Total entities:", sum(label_counts.values()))

print("\nENTITY DISTRIBUTION:")
for label, count in sorted(label_counts.items()):
    print(f"{label}: {count}")

print("\nDUPLICATE TRANSCRIPTS:")
duplicates = [
    files for files in duplicate_transcripts.values()
    if len(files) > 1
]

if duplicates:
    for files in duplicates:
        print(files)
else:
    print("No duplicate transcripts found.")

print("\nOVERLAPPING ENTITIES:", len(overlaps))
for item in overlaps[:15]:
    print(item)

print("\nVALIDATION ERRORS:", len(errors))
for error in errors[:20]:
    print(error)

print("\nSAMPLE EXTRACTED ENTITIES:")
for entry in data[:3]:
    print(f"\n{entry['audio']}:")
    for entity in entry["entities"]:
        extracted = entry["text"][
            entity["start"]:entity["end"]
        ]
        print(f"{extracted} -> {entity['label']}")

print("\nVALIDATION FINISHED")
