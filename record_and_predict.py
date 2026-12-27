
import sounddevice as sd
import soundfile as sf
import requests
import numpy as np

# Recording configuration
SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 15

API_URL = "http://127.0.0.1:8000/upload-audio"

# Record audio
print("Recording will start in 2 seconds...")
sd.sleep(2000)

print("Recording started! Speak now.")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="float32"
)

sd.wait()

print("Recording completed!")

# Save audio
audio = audio.flatten()

sf.write(
    "recorded_audio.wav",
    audio,
    SAMPLE_RATE,
    subtype="PCM_16"
)

print("Audio saved successfully!")

# Send audio to FastAPI
with open("recorded_audio.wav", "rb") as audio_file:

    files = {
        "file": (
            "recorded_audio.wav",
            audio_file,
            "audio/wav"
        )
    }

    response = requests.post(API_URL, files=files)

# Display results
if response.status_code == 200:

    result = response.json()

    print("\nTRANSCRIPTION:")
    print(result["transcription"])

    print("\nEXTRACTED ENTITIES:")

    for entity in result["entities"]:
        print(
            f'{entity["text"]} --> {entity["label"]}'
        )

else:
    print("API Error:", response.text)
