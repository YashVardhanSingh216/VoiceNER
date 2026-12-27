
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
JSON_PATH = BASE_DIR / "annotated_data.json"

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

print("=" * 55)
print("DATASET STRUCTURE INSPECTION")
print("=" * 55)

# 1. Count annotation formats and audio filename keys
format_counts = Counter()
audio_key_counts = Counter()

for entry in data:
    audio_key = (
        "audio" if "audio" in entry
        else "audio_file" if "audio_file" in entry
        else "missing"
    )
    audio_key_counts[audio_key] += 1

    entities = entry.get("entities", [])

    if entities and all(
        "start" in e and "end" in e and "label" in e
        for e in entities
    ):
        format_counts["start/end format"] += 1

    elif entities and all(
        "text" in e and "label" in e
        for e in entities
    ):
        format_counts["text/label format"] += 1

    elif not entities:
        format_counts["empty entities"] += 1

    else:
        format_counts["mixed or invalid format"] += 1

print("\nANNOTATION FORMATS:")
print(format_counts)

print("\nAUDIO KEY FORMATS:")
print(audio_key_counts)

# 2. Validate character offsets and entity text
offset_errors = []
text_errors = []

for entry in data:
    sentence = entry.get("text", "")

    for entity in entry.get("entities", []):
        if "start" in entity and "end" in entity:
            start = entity["start"]
            end = entity["end"]
            actual = sentence[start:end]

            if actual != sentence[start:end] or start < 0 or end > len(sentence):
                offset_errors.append((entry.get("audio", entry.get("audio_file")), entity))

        elif "text" in entity:
            entity_text = entity["text"]

            if entity_text.lower() not in sentence.lower():
                text_errors.append((
                    entry.get("audio", entry.get("audio_file")),
                    entity_text
                ))

print("\nENTITY VALIDATION:")
print("Text-format entities not found in transcript:", len(text_errors))

for error in text_errors[:15]:
    print(error)

# 3. Find WAV files throughout the project folder
wav_files = list(PROJECT_DIR.rglob("*.wav"))

print("\nAUDIO FILE SEARCH:")
print("Project directory:", PROJECT_DIR)
print("WAV files found:", len(wav_files))

for file in wav_files[:60]:
    print(file)

# 4. Show the first entry using each format
print("\nFORMAT TRANSITION:")
for i, entry in enumerate(data):
    entities = entry.get("entities", [])

    if entities and "text" in entities[0]:
        print("First text/label entry:", i + 1)
        print("Audio:", entry.get("audio", entry.get("audio_file")))
        break

print("\nINSPECTION COMPLETED")
