import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

TRANSCRIPT_PATH = BASE_DIR / "transcription" / "transcripts.json"
AUDIO_DIR = BASE_DIR / "audio"

with open(TRANSCRIPT_PATH, "r", encoding="utf-8") as file:
    transcripts = json.load(file)

print("Total transcript entries:", len(transcripts))

for filename in transcripts:
    if filename.startswith("audio_26") or filename.startswith("audio_27"):
        print(filename, "->", "Found" if (AUDIO_DIR / filename).exists() else "Missing")