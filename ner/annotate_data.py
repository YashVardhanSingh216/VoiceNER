import json
import spacy
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "transcription" / "transcripts.json"
OUTPUT_PATH = BASE_DIR / "ner" / "annotated_data.json"

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Load transcripts
with open(INPUT_PATH, "r", encoding="utf-8") as file:
    transcripts = json.load(file)


# Your existing entity annotations
ALL_ENTITY_LABELS = {

    "audio_01.wav": {
        "Arjun Mehta": "PERSON",
        "machine learning engineer": "OCCUPATION",
        "Microsoft": "ORG",
        "Hyderabad": "LOCATION",
        "BTECH": "DEGREE",
        "IIT Bombay": "INSTITUTION",
        "Python": "SKILLS",
        "SQL": "SKILLS",
        "TensorFlow": "SKILLS",
        "Pytorch": "SKILLS",
        "natural language processing": "SKILLS",
        "deep learning": "SKILLS",
        "Priya Sharma": "PERSON",
        "data scientist": "OCCUPATION",
        "Amazon": "ORG",
        "Bangalore": "LOCATION",
        "M-Tech": "DEGREE",
        "NIT Trichy": "INSTITUTION"
    },

    "audio_02.wav": {
        "Rohan Verma": "PERSON",
        "data scientist": "OCCUPATION",
        "Google": "ORG",
        "Mumbai": "LOCATION",
        "Bachelor of Technology in Mathematics": "DEGREE",
        "Delhi Technological University": "INSTITUTION",
        "Python": "SKILLS",
        "Machine Learning": "SKILLS",
        "SQL": "SKILLS",
        "Data Visualization": "SKILLS"
    },

    "audio_03.wav": {
        "Kunal Kapoor": "PERSON",
        "software developer": "OCCUPATION",
        "Infosys": "ORG",
        "Pune": "LOCATION",
        "BTEC": "DEGREE",
        "VIT Vellore": "INSTITUTION",
        "Java": "SKILLS",
        "Python": "SKILLS",
        "React": "SKILLS",
        "Cloud Computing": "SKILLS"
    },

    "audio_04.wav": {
        "Aman Gupta": "PERSON",
        "Artificial Intelligence Engineer": "OCCUPATION",
        "Microsoft": "ORG",
        "Hyderabad": "LOCATION",
        "MTECH": "DEGREE",
        "IIT Kanpur": "INSTITUTION",
        "deep learning": "SKILLS",
        "computer vision": "SKILLS",
        "pytorch": "SKILLS",
        "natural language processing": "SKILLS"
    },

    "audio_05.wav": {
        "Priya Singh": "PERSON",
        "business analyst": "OCCUPATION",
        "Deloitte": "ORG",
        "Delhi": "LOCATION",
        "MBA": "DEGREE",
        "IIM Bangalore": "INSTITUTION",
        "Excel": "SKILLS",
        "SQL": "SKILLS",
        "Power BI": "SKILLS",
        "Tableau": "SKILLS",
        "statistical analysis": "SKILLS"
    },

    "audio_06.wav": {
        "Devanshi Malhotra": "PERSON",
        "cyber security analyst": "OCCUPATION",
        "IBM": "ORG",
        "Chennai": "LOCATION",
        "BTECH": "DEGREE",
        "NIT Warangal": "INSTITUTION",
        "Linux": "SKILLS",
        "Python": "SKILLS",
        "networking": "SKILLS",
        "ethical hacking": "SKILLS",
        "network security": "SKILLS"
    },

    "audio_07.wav": {
        "Ananya Rao": "PERSON",
        "machine learning engineer": "OCCUPATION",
        "Amazon": "ORG",
        "Bangalore": "LOCATION",
        "M-Tech": "DEGREE",
        "IIT Hyderabad": "INSTITUTION",
        "TensorFlow": "SKILLS",
        "PyTorch": "SKILLS",
        "ScikitLearn": "SKILLS",
        "large language models": "SKILLS"
    },

    "audio_08.wav": {
        "Vikram Patel": "PERSON",
        "Database Administrator": "OCCUPATION",
        "Oracle": "ORG",
        "Ahmedabad": "LOCATION",
        "Bachelor of Engineering": "DEGREE",
        "Nirma University": "INSTITUTION",
        "MySQL": "SKILLS",
        "PostgreSQL": "SKILLS",
        "MongoDB": "SKILLS",
        "Database Optimization": "SKILLS",
        "Python": "SKILLS"
    },

    "audio_09.wav": {
        "Sneha Sharma": "PERSON",
        "research scientist": "OCCUPATION",
        "Samsung": "ORG",
        "Noida": "LOCATION",
        "PhD": "DEGREE",
        "IIT Madras": "INSTITUTION",
        "deep learning": "SKILLS",
        "neural networks": "SKILLS",
        "computer vision": "SKILLS",
        "natural language processing": "SKILLS"
    },

    "audio_10.wav": {
        "Rahul Mehta": "PERSON",
        "cloud engineer": "OCCUPATION",
        "Accenture": "ORG",
        "Gurugram": "LOCATION",
        "BTEC": "DEGREE",
        "Thapar Institute of Engineering and Technology": "INSTITUTION",
        "AWS": "SKILLS",
        "Docker": "SKILLS",
        "Kubernetes": "SKILLS",
        "Python": "SKILLS",
        "distributed systems": "SKILLS"
    },

    "audio_11.wav": {
        "Ankit Kumar": "PERSON",
        "data analyst": "OCCUPATION",
        "Flipkart": "ORG",
        "Kolkata": "LOCATION",
        "BSc": "DEGREE",
        "Banaras Hindu University": "INSTITUTION",
        "Python": "SKILLS",
        "SQL": "SKILLS",
        "Excel": "SKILLS",
        "Power BI": "SKILLS",
        "machine learning": "SKILLS"
    },

    "audio_12.wav": {
        "Jaipur": "LOCATION",
        "Hawa Mahal": "LOCATION",
        "Amber Fort": "LOCATION",
        "Ajmer": "LOCATION",
        "Dargah Sharif": "LOCATION"
    },

    "audio_13.wav": {
        "Rohit": "PERSON",
        "Yellow Chilli": "ORG",
        "Lucknow": "LOCATION"
    },

    "audio_14.wav": {
        "Anjali Verma": "PERSON",
        "Sunrise Public School": "INSTITUTION",
        "Gorakhpur": "LOCATION"
    },

    "audio_15.wav": {
        "India": "LOCATION",
        "Australia": "LOCATION",
        "Virat Kohli": "PERSON",
        "Jasprit Bumrah": "PERSON"
    },

    "audio_16.wav": {
        "Reliance Digital": "ORG",
        "Delhi": "LOCATION",
        "Amazon": "ORG",
        "Flipkart": "ORG"
    },

    "audio_17.wav": {
        "Rajkumar Hirani": "PERSON"
    },

    "audio_18.wav": {},

    "audio_19.wav": {
        "Gorakhpur": "LOCATION",
        "eastern Uttar Pradesh": "LOCATION"
    },

    "audio_20.wav": {
        "Varanasi": "LOCATION"
    },

    "audio_21.wav": {
        "State Bank of India": "ORG"
    },

    "audio_22.wav": {
        "New Delhi": "LOCATION"
    },

    "audio_23.wav": {
        "Apollo Hospital": "ORG",
        "Lucknow": "LOCATION"
    },

    "audio_24.wav": {},

    "audio_25.wav": {
        "Gorakhpur": "LOCATION",
        "Lucknow": "LOCATION"
    },

    "audio_26.wav":{
        "Akash": "PERSON",
        "Bachelor of Technology": "DEGREE",
        "Indian Institute of Information Technology, Bhagalpur": "INSTITUTION"
    }
}


# Validate and collect annotations
ANNOTATED_DATA = []

ALL_ENTITY_LABELS_SET = {
    "PERSON",
    "OCCUPATION",
    "ORG",
    "LOCATION",
    "DEGREE",
    "INSTITUTION",
    "SKILLS"
}

for audio_name, entity_labels in ALL_ENTITY_LABELS.items():

    if audio_name not in transcripts:
        print(f"\nTranscript not found: {audio_name}")
        continue

    text = transcripts[audio_name]
    entities = []
    valid_entities = []

    print(f"\n{audio_name}")
    print("-" * 40)

    for entity, label in entity_labels.items():

        if label not in ALL_ENTITY_LABELS_SET:
            print(f"Invalid label: {label}")
            continue

        start = text.find(entity)

        if start == -1:
            print(f"Entity not found: {entity}")
            continue

        end = start + len(entity)

        entities.append((start, end, label))

    # Validate character boundaries using spaCy
    doc = nlp.make_doc(text)

    valid_count = 0

    for start, end, label in entities:

        span = doc.char_span(start, end, label=label)

        if span is None:
            print("Invalid boundary:", text[start:end])

        else:
            print(span.text, "->", span.label_)

            valid_entities.append({
                "start": start,
                "end": end,
                "label": label
            })

            valid_count += 1

    print("Total annotated entities:", valid_count)

    # Store annotations for this recording
    ANNOTATED_DATA.append({
        "audio": audio_name,
        "text": text,
        "entities": valid_entities
    })


# Save annotated dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(
        ANNOTATED_DATA,
        file,
        indent=4,
        ensure_ascii=False
    )


# Final summary
total_entities = sum(
    len(item["entities"])
    for item in ANNOTATED_DATA
)

print("\n" + "=" * 40)
print("ANNOTATION SUMMARY")
print("=" * 40)

print("Total recordings:", len(ANNOTATED_DATA))
print("Total entities:", total_entities)
print("Dataset saved at:", OUTPUT_PATH)