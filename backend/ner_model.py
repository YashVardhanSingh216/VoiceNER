
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification


# Path to your trained model
MODEL_PATH = "models/voice_ner_best_model"

# Select device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load tokenizer and model only once

MODEL_ID = "Yash216/voice-ner-model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()


def extract_entities(text):

    # Tokenize input text
    inputs = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=256
    )

    # Get character offsets
    offsets = inputs.pop("offset_mapping")[0].tolist()

    # Move inputs to device
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Model prediction
    with torch.no_grad():
        outputs = model(**inputs)

    # Convert logits into probabilities
    probabilities = torch.softmax(outputs.logits, dim=2)[0]

    # Get predicted labels and their probabilities
    predictions = torch.argmax(probabilities, dim=1).tolist()

    token_confidences = probabilities.max(dim=1).values.tolist()

    entities = []
    current_entity = None

    def save_entity(entity):
        if entity:
            entity["confidence"] = round(
                float(np.mean(entity["token_confidences"])), 4
            )

            entity.pop("token_confidences")
            entities.append(entity)

    for prediction, confidence, (start, end) in zip(
        predictions, token_confidences, offsets
    ):

        # Skip special tokens
        if start == end:
            continue

        label = model.config.id2label[prediction]

        if label == "O":
            save_entity(current_entity)
            current_entity = None
            continue

        tag, entity_type = label.split("-", 1)

        if tag == "B":
            save_entity(current_entity)

            current_entity = {
                "text": text[start:end],
                "label": entity_type,
                "start": start,
                "end": end,
                "token_confidences": [confidence]
            }

        elif tag == "I":

            if current_entity and current_entity["label"] == entity_type:

                current_entity["text"] = text[
                    current_entity["start"]:end
                ]

                current_entity["end"] = end

                current_entity["token_confidences"].append(confidence)

            else:
                save_entity(current_entity)

                current_entity = {
                    "text": text[start:end],
                    "label": entity_type,
                    "start": start,
                    "end": end,
                    "token_confidences": [confidence]
                }

    # Save the final entity
    save_entity(current_entity)

    return entities
