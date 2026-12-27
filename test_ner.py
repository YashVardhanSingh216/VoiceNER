
from backend.ner_model import extract_entities

text = """
My name is Rahul Sharma. I am a Machine Learning Engineer
at Google in Bangalore. I completed BTech in Mathematics
from IIT Delhi and know Python, SQL and PyTorch.
"""

entities = extract_entities(text)

for entity in entities:
    print(entity)
