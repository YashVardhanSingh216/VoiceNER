import json
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent / "voice_ner_dataset_360.json"

with DATASET_PATH.open("r", encoding="utf-8") as file:
    dataset = json.load(file)

def to_spacy_format(split_name):
    examples = []
    for item in dataset["splits"][split_name]:
        entities = [
            (entity["start"], entity["end"], entity["label"])
            for entity in item["entities"]
        ]
        examples.append((item["text"], {"entities": entities}))
    return examples

TRAIN_DATA = to_spacy_format("train")
VALIDATION_DATA = to_spacy_format("validation")
TEST_DATA = to_spacy_format("test")

if __name__ == "__main__":
    print("Training examples:", len(TRAIN_DATA))
    print("Validation examples:", len(VALIDATION_DATA))
    print("Test examples:", len(TEST_DATA))
    print("Total examples:", len(TRAIN_DATA) + len(VALIDATION_DATA) + len(TEST_DATA))
