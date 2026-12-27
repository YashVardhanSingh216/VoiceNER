
import numpy as np
from scipy.io import wavfile
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "audio" / "normalized_audio.wav"
OUTPUT_PATH = BASE_DIR / "audio" / "speech_only.wav"

# Read audio
sample_rate, audio = wavfile.read(INPUT_PATH)

# Ensure float32
audio = audio.astype(np.float32)

# Convert stereo to mono if necessary
if audio.ndim == 2:
    audio = audio.mean(axis=1)

# Load VAD model
from silero_vad import load_silero_vad, get_speech_timestamps
import torch

model = load_silero_vad(onnx=True)

audio_tensor = torch.from_numpy(audio)

# Detect speech
speech_timestamps = get_speech_timestamps(
    audio_tensor,
    model,
    sampling_rate=sample_rate
)

# Extract individual speech segments
speech_segments = []

for segment in speech_timestamps:
    start = segment["start"]
    end = segment["end"]

    speech = audio[start:end]
    speech_segments.append(speech)

# Combine segments
if speech_segments:
    speech_only = np.concatenate(speech_segments)

    # Save extracted speech
    wavfile.write(OUTPUT_PATH, sample_rate, speech_only)

    print("Speech extraction completed!")
    print("Number of segments:", len(speech_segments))
    print("Original duration:", len(audio) / sample_rate, "seconds")
    print("Extracted duration:", len(speech_only) / sample_rate, "seconds")
    print("Saved at:", OUTPUT_PATH)

else:
    print("No speech detected.")
