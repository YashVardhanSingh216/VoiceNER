
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
NER_DIR = BASE_DIR / "ner"

INPUT_FILE = NER_DIR / "combined_data.json"
OUTPUT_DIR = NER_DIR / "splits"
OUTPUT_DIR.mkdir(exist_ok=True)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

real_data = [x for x in data if x["source"] == "real"]
synthetic_data = [x for x in data if x["source"] == "synthetic_tts"]

# Split real recordings: 70% train, 30% temporary
real_train, real_temp = train_test_split(
    real_data,
    test_size=15,
    random_state=42
)

# Split temporary real data into validation and test
real_val, real_test = train_test_split(
    real_temp,
    test_size=8,
    random_state=42
)

# All synthetic recordings go into training
train_data = real_train + synthetic_data

# Save each split
splits = {
    "train": train_data,
    "validation": real_val,
    "test": real_test
}

for split_name, split_data in splits.items():
    output_file = OUTPUT_DIR / f"{split_name}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=4, ensure_ascii=False)

    print(f"{split_name}: {len(split_data)} samples")

# Verify source separation
print("\nSOURCE DISTRIBUTION")

for split_name, split_data in splits.items():
    counts = Counter(x["source"] for x in split_data)
    print(split_name, dict(counts))

print("\nDataset splitting completed!")
