import json
from pathlib import Path

BASE_DIR = Path(r"C:\DataScience\ML Projects\Voice_NER")

AUDIO_DIR = BASE_DIR /"audio"/ "synthetic_audio"
ANNOTATION_FILE = BASE_DIR / "ner" / "synthetic_audio_annotations.json"

with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Annotation records:", len(data))
print("Audio files:", len(list(AUDIO_DIR.glob("*.wav"))))

missing = [
    item["audio"]
    for item in data
    if not (AUDIO_DIR / item["audio"]).exists()
]

print("Missing audio files:", len(missing))