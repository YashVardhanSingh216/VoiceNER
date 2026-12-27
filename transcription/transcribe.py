
import torch
import soundfile as sf
from pathlib import Path
from transformers import pipeline

BASE_DIR = Path(__file__).resolve().parent.parent

AUDIO_PATH = BASE_DIR / "audio" / "speech_only.wav"

# Select device
device = 0 if torch.cuda.is_available() else -1

# Load Whisper model
asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base",
    device=device
)

# Load audio
audio, sample_rate = sf.read(AUDIO_PATH)

# Transcribe
result = asr(
    {
        "raw": audio,
        "sampling_rate": sample_rate
    }
)

transcription = result["text"]

print("\nTranscription:")
print(transcription)

# Save transcription
OUTPUT_PATH = BASE_DIR / "transcription" / "transcription.txt"

OUTPUT_PATH.write_text(transcription, encoding="utf-8")

print("\nTranscription saved at:", OUTPUT_PATH)
