
import json
from pathlib import Path
from collections import Counter

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "ner" / "splits"
OUTPUT_DIR = BASE_DIR / "ner" / "processed"

OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256

LABELS = [
    "O",
    "B-PERSON", "I-PERSON",
    "B-LOCATION", "I-LOCATION",
    "B-ORG", "I-ORG",
    "B-OCCUPATION", "I-OCCUPATION",
    "B-DEGREE", "I-DEGREE",
    "B-INSTITUTION", "I-INSTITUTION",
    "B-SKILLS", "I-SKILLS"
]

label2id = {label: i for i, label in enumerate(LABELS)}
id2label = {i: label for label, i in label2id.items()}

# --------------------------------------------------
# 2. LOAD SPLITS
# --------------------------------------------------

def load_json(filename):
    with open(SPLIT_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)

train_data = load_json("train.json")
val_data = load_json("validation.json")
test_data = load_json("test.json")

print("Loaded splits:")
print("Train:", len(train_data))
print("Validation:", len(val_data))
print("Test:", len(test_data))

# --------------------------------------------------
# 3. LOAD TOKENIZER
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# --------------------------------------------------
# 4. TOKENIZATION AND BIO ALIGNMENT
# --------------------------------------------------

def tokenize_and_align(example):
    text = example["text"]

    encoding = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        return_offsets_mapping=True
    )

    offsets = encoding.pop("offset_mapping")
    token_labels = []

    entities = example["entities"]

    for token_start, token_end in offsets:

        # Special tokens and padding
        if token_start == token_end:
            token_labels.append(-100)
            continue

        label = "O"

        for entity in entities:
            ent_start = entity["start"]
            ent_end = entity["end"]

            if token_start >= ent_start and token_end <= ent_end:
                prefix = (
                    "B-" if token_start == ent_start else "I-"
                )
                label = prefix + entity["label"]
                break

        token_labels.append(
            label2id[label]
        )

    encoding["labels"] = token_labels

    return encoding

# --------------------------------------------------
# 5. CONVERT TO HUGGING FACE DATASETS
# --------------------------------------------------

def prepare_split(data):
    dataset = Dataset.from_list(data)

    return dataset.map(
        tokenize_and_align,
        remove_columns=dataset.column_names
    )

tokenized_datasets = DatasetDict({
    "train": prepare_split(train_data),
    "validation": prepare_split(val_data),
    "test": prepare_split(test_data)
})

# --------------------------------------------------
# 6. VALIDATION REPORT
# --------------------------------------------------

print("\nTOKENIZATION REPORT")

for split_name, dataset in tokenized_datasets.items():
    print(
        f"{split_name}: {len(dataset)} examples"
    )

print("\nSample input IDs:")
print(tokenized_datasets["train"][0]["input_ids"])

print("\nSample labels:")
print([
    id2label[x] if x != -100 else "IGNORED"
    for x in tokenized_datasets["train"][0]["labels"]
])

# --------------------------------------------------
# 7. SAVE PROCESSED DATA
# --------------------------------------------------

tokenized_datasets.save_to_disk(str(OUTPUT_DIR))
tokenizer.save_pretrained(str(OUTPUT_DIR / "tokenizer"))

print("\nProcessed dataset saved to:", OUTPUT_DIR)
print("Preparation completed!")
