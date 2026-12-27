import spacy

# Load pretrained spaCy model
nlp = spacy.load("en_core_web_sm")

# Example transcription
text = """
Hello, my name is Rahul Sharma.
I am a software engineer working at Google in Bangalore.
I completed my BTech from IIT Delhi.
"""

# Process text
doc = nlp(text)

# Extract entities
print("Extracted Entities:\n")

for ent in doc.ents:
    print("Entity:", ent.text)
    print("Label:", ent.label_)
    print("----------------")

print("\nToken Analysis:\n")

for token in doc:
    print(
        token.text,
        "| POS:", token.pos_,
        "| Tag:", token.tag_,
        "| Entity:", token.ent_type_
    )

ner = nlp.get_pipe("ner")

print("\nAvailable NER Labels:\n")

for label in ner.labels:
    print(label)