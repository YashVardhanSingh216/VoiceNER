
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR / "annotated_data.json"

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

print("PROJECT DIRECTORY:", BASE_DIR)
print("JSON TYPE:", type(data))
print("TOTAL ENTRIES:", len(data))

print("\nFIRST TWO ENTRIES:")
for entry in data[:2]:
    print(json.dumps(entry, indent=2, ensure_ascii=False))

print("\nLAST TWO ENTRIES:")
for entry in data[-2:]:
    print(json.dumps(entry, indent=2, ensure_ascii=False))

print("\nALL WAV FILES FOUND:")
wav_files = list(BASE_DIR.rglob("*.wav"))

for file in wav_files:
    print(file)

print("\nTOTAL WAV FILES:", len(wav_files))
