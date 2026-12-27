import spacy
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "voice_ner_model_v2"

nlp = spacy.load(MODEL_PATH)

# text = """
# Hello, my name is Rahul Sharma.
# I work as a machine learning engineer at Google in Bangalore.
# I completed my BTech from IIT Delhi.
# I have experience with Python, SQL and TensorFlow.
# """

text = """
Hello everyone, my name is Akash and I am from Delhi.
I am currently pursuing my Bachelor of Technology at
Indian Institute of Information Technology, Bhagalpur.
"""

doc = nlp(text)

for ent in doc.ents:
    print(f"{ent.text} -> {ent.label_}")