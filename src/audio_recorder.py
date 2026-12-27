
import sounddevice as sd
from scipy.io.wavfile import write
import os

SAMPLE_RATE = 16000
DURATION = 30
CHANNELS = 1

OUTPUT_DIR = "audio/recordings"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(OUTPUT_DIR, "voice.wav")

print(sd.query_devices())

print("\nStart speaking...")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="int32"
)

sd.wait()

write(OUTPUT_FILE, SAMPLE_RATE, audio)

print(f"\nRecording saved successfully: {OUTPUT_FILE}")



