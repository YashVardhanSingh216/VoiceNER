
# Voice-Based Named Entity Recognition (Voice NER)

app-link : https://huggingface.co/spaces/Yash216/VoiceNER-ZeroGPU

An AI-powered application that converts spoken language into text and extracts useful information such as names, locations, institutions, occupations, degrees, and skills.

## Features

- Real-time microphone recording.
- Audio file upload.
- Speech-to-text using OpenAI Whisper Base.
- Named Entity Recognition using fine-tuned DistilBERT.
- Voice Activity Detection using WebRTC VAD.
- Audio preprocessing and sample-rate conversion.
- Entity confidence scores.
- FastAPI backend.
- Streamlit frontend.
- Download extracted results in JSON and CSV formats.
- Input validation and error handling.

## Architecture

```text
Microphone / Audio Upload
          |
          v
    Streamlit Frontend
          |
          v
     FastAPI Backend
          |
          v
   Audio Preprocessing
          |
          v
     WebRTC VAD
          |
          v
     Whisper ASR
          |
          v
  Transcript Validation
          |
          v
   DistilBERT NER
          |
          v
    Extracted Entities
          |
          v
   JSON / CSV Results
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Speech Recognition | Whisper Base |
| NER Model | Fine-tuned DistilBERT |
| Deep Learning | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Voice Activity Detection | WebRTC VAD |
| Backend | FastAPI |
| Frontend | Streamlit |
| Audio Processing | NumPy, SciPy, SoundFile |

## Project Structure

```text
Voice_NER/
│
├── app/
│   └── app.py
│
├── backend/
│   ├── main.py
│   └── ner_model.py
│
├── models/
│   └── voice_ner_best_model/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd Voice_NER
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the trained NER model

Place your fine-tuned model inside:

```text
models/voice_ner_best_model/
```

The model directory should contain the required model weights, configuration, and tokenizer files.

## Running the Application

Open two terminals in VS Code.

**Terminal 1: Start FastAPI**

```bash
python -m uvicorn backend.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

**Terminal 2: Start Streamlit**

```bash
streamlit run app/app.py
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/extract-entities` | Extract entities from text |
| POST | `/upload-audio` | Transcribe audio and extract entities |

## Entity Categories

The model is designed to extract:

- PERSON
- LOCATION
- ORG
- INSTITUTION
- OCCUPATION
- DEGREE
- SKILLS

## Limitations

- Speech recognition can produce incorrect transcriptions in noisy environments.
- VAD may occasionally mistake background noise for speech or miss quiet speech.
- Entity confidence scores are not guarantees of correctness.
- Model performance should be evaluated on a larger independent real-world test dataset.

## Future Improvements

- Improve speech segmentation.
- Support multilingual speech.
- Improve performance in noisy environments.
- Expand real-world training and evaluation datasets.
- Deploy the application online.

## License

Add a suitable open-source license before distributing or allowing reuse of this project.
