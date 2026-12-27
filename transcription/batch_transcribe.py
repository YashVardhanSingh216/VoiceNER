
import torch
import soundfile as sf
import json
from pathlib import Path
from transformers import pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
AUDIO_DIR = BASE_DIR / "audio"
OUTPUT_PATH = BASE_DIR / "transcription" / "transcripts.json"

device = 0 if torch.cuda.is_available() else -1

asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base",
    device=device
)

transcripts = {}

audio_files = sorted(AUDIO_DIR.glob("audio_*.wav"))

for audio_path in audio_files:

    print(f"\nProcessing: {audio_path.name}")

    audio, sample_rate = sf.read(audio_path)

    result = asr({
        "raw": audio,
        "sampling_rate": sample_rate
    })

    transcription = result["text"]

    transcripts[audio_path.name] = transcription

    print("Transcript:", transcription)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(transcripts, file, indent=4, ensure_ascii=False)

print("\nAll recordings processed!")
print("Total files:", len(transcripts))
print("Saved at:", OUTPUT_PATH)
