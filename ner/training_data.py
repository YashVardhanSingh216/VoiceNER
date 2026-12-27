SENTENCES = [
    {
        "text": "Rahul Sharma is a software engineer at Google in Bangalore. He completed his BTech from IIT Delhi.",
        "entities": {
            "Rahul Sharma": "PERSON",
            "software engineer": "OCCUPATION",
            "Google": "ORG",
            "Bangalore": "LOCATION",
            "BTech": "DEGREE",
            "IIT Delhi": "INSTITUTION"
        }
    },
    {
        "text": "Priya works as a data scientist at Microsoft in Hyderabad. She completed her MBA from IIM Bangalore.",
        "entities": {
            "Priya": "PERSON",
            "data scientist": "OCCUPATION",
            "Microsoft": "ORG",
            "Hyderabad": "LOCATION",
            "MBA": "DEGREE",
            "IIM Bangalore": "INSTITUTION"
        }
    },
    {
        "text": "Aman is a machine learning engineer at Amazon in Mumbai. He earned his BTech from NIT Trichy.",
        "entities": {
            "Aman": "PERSON",
            "machine learning engineer": "OCCUPATION",
            "Amazon": "ORG",
            "Mumbai": "LOCATION",
            "BTech": "DEGREE",
            "NIT Trichy": "INSTITUTION"
        }
    },
    {
        "text": "Neha is an AI engineer at NVIDIA in Pune. She completed her MTech from IIT Bombay and knows Python, SQL and TensorFlow.",
        "entities": {
            "Neha": "PERSON",
            "AI engineer": "OCCUPATION",
            "NVIDIA": "ORG",
            "Pune": "LOCATION",
            "MTech": "DEGREE",
            "IIT Bombay": "INSTITUTION",
            "Python": "SKILLS",
            "SQL": "SKILLS",
            "TensorFlow": "SKILLS"
        }
    },
    {
        "text": "I know Python and SQL.",
        "entities": {
            "Python": "SKILLS",
            "SQL": "SKILLS"
        }
    },
    {
        "text": "My name is Priya.",
        "entities": {
            "Priya": "PERSON"
        }
    },
    {
        "text": "I graduated from IIT Bombay with an MTech degree.",
        "entities": {
            "IIT Bombay": "INSTITUTION",
            "MTech": "DEGREE"
        }
    },
    {
        "text": "Currently, I work at NVIDIA as an AI engineer.",
        "entities": {
            "NVIDIA": "ORG",
            "AI engineer": "OCCUPATION"
        }
    },
    {
        "text": "I am currently learning machine learning and deep learning.",
        "entities": {
            "machine learning": "SKILLS",
            "deep learning": "SKILLS"
        }
    },
    {
        "text": "My name is Arjun Verma and I live in Lucknow.",
        "entities": {
            "Arjun Verma": "PERSON",
            "Lucknow": "LOCATION"
        }
    },
    {
        "text": "I completed my BTech and know Python, Java and SQL.",
        "entities": {
            "BTech": "DEGREE",
            "Python": "SKILLS",
            "Java": "SKILLS",
            "SQL": "SKILLS"
        }
    }
]

TRAIN_DATA = []

for item in SENTENCES:
    text = item["text"]
    entities = []

    for entity, label in item["entities"].items():
        start = text.find(entity)
        end = start + len(entity)

        entities.append((start, end, label))

    TRAIN_DATA.append((text, {"entities": entities}))


# *******************************************************************************************
    
import spacy
from training_data import TRAIN_DATA

nlp = spacy.blank("en")

# Data Validation

for text, annotations in TRAIN_DATA:
    doc = nlp.make_doc(text)

    entities = annotations["entities"]

    spans = [
        doc.char_span(start, end, label=label)
        for start, end, label in entities
    ]

    if None in spans:
        print("Invalid entity boundary found!")

    else:
        print("All entity boundaries are valid!")

# Custom Labelling of text

for text, annotations in TRAIN_DATA:
    doc = nlp.make_doc(text)

    for start, end, label in annotations["entities"]:
        print(text[start:end], "->", label)


# ***************************************************************************************

from collections import Counter

label_counts = Counter()

for text, annotations in TRAIN_DATA:
    for start, end, label in annotations["entities"]:
        label_counts[label] += 1

print("\nEntity Distribution:\n")

for label, count in label_counts.items():
    print(f"{label}: {count}")

print("\nTotal sentences:", len(TRAIN_DATA))
print("Total entities:", sum(label_counts.values()))