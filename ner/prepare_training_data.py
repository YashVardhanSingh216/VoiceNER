
import json
import re
from pathlib import Path
from collections import Counter

from sklearn.model_selection import GroupShuffleSplit

# -----------------------------------------
# PATHS AND SETTINGS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "normalized_data.json"
OUTPUT_DIR = BASE_DIR / "kaggle_dataset"

OUTPUT_DIR.mkdir(exist_ok=True)

LABELS = [
    "PERSON",
    "LOCATION",
    "ORG",
    "OCCUPATION",
    "DEGREE",
    "INSTITUTION",
    "SKILLS"
]

# -----------------------------------------
# LOAD DATA
# -----------------------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Original entries:", len(data))

# -----------------------------------------
# VALIDATE DATA
# -----------------------------------------

for entry in data:

    audio = entry["audio"]
    text = entry["text"]

    if audio == "audio_41.wav":
        raise ValueError(
            "audio_41.wav is still in the dataset. "
            "Remove its annotation first."
        )

    for entity in entry["entities"]:

        start = entity["start"]
        end = entity["end"]
        label = entity["label"]

        if label not in LABELS:
            raise ValueError(
                f"Invalid label in {audio}: {label}"
            )

        if start < 0 or end > len(text) or start >= end:
            raise ValueError(
                f"Invalid offsets in {audio}: {entity}"
            )

# -----------------------------------------
# NORMALIZE TEXT FOR DUPLICATE DETECTION
# -----------------------------------------

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


groups = [
    normalize_text(entry["text"])
    for entry in data
]

unique_groups = len(set(groups))

print("Unique transcript groups:", unique_groups)

# -----------------------------------------
# SPLIT: 70% TRAIN, 15% VALIDATION, 15% TEST
# -----------------------------------------

# First split: 70% train and 30% temporary

splitter_1 = GroupShuffleSplit(
    n_splits=1,
    train_size=0.70,
    random_state=42
)

train_idx, temp_idx = next(
    splitter_1.split(data, groups=groups)
)

train_data = [data[i] for i in train_idx]

temp_data = [data[i] for i in temp_idx]

temp_groups = [groups[i] for i in temp_idx]

# Second split: divide remaining data equally

splitter_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    splitter_2.split(temp_data, groups=temp_groups)
)

validation_data = [temp_data[i] for i in val_idx]
test_data = [temp_data[i] for i in test_idx]

# -----------------------------------------
# CHECK FOR DATA LEAKAGE
# -----------------------------------------

train_groups = {
    normalize_text(x["text"]) for x in train_data
}

val_groups = {
    normalize_text(x["text"]) for x in validation_data
}

test_groups = {
    normalize_text(x["text"]) for x in test_data
}

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

# -----------------------------------------
# SAVE DATASETS
# -----------------------------------------

datasets = {
    "train.json": train_data,
    "validation.json": validation_data,
    "test.json": test_data
}

for filename, records in datasets.items():

    with open(OUTPUT_DIR / filename, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

# Save entity label names

with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
    json.dump(LABELS, f, indent=2)

# -----------------------------------------
# REPORT
# -----------------------------------------

print("\n" + "=" * 50)
print("TRAINING DATA PREPARATION REPORT")
print("=" * 50)

for name, records in datasets.items():

    entity_count = sum(
        len(record["entities"]) for record in records
    )

    print(f"{name}: {len(records)} transcripts, {entity_count} entities")

print("\nTotal transcripts:", len(data))
print("Total unique transcript groups:", unique_groups)

print("\nDuplicate leakage check: PASSED")

print("\nEntity distribution:")

distribution = Counter()

for entry in data:
    for entity in entry["entities"]:
        distribution[entity["label"]] += 1

for label, count in sorted(distribution.items()):
    print(f"{label}: {count}")

print("\nOutput folder:", OUTPUT_DIR)
print("Dataset preparation completed!")
