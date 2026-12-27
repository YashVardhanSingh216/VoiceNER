
import torch
import numpy as np
from scipy.io import wavfile

from silero_vad import load_silero_vad, get_speech_timestamps

# 1. Load normalized audio using SciPy
sample_rate, audio = wavfile.read("audio/normalized_audio.wav")

# 2. Convert to float32
audio = audio.astype(np.float32)

# 3. Convert stereo to mono if necessary
if audio.ndim == 2:
    audio = audio.mean(axis=1)

# 4. Convert NumPy array to PyTorch tensor
audio = torch.from_numpy(audio)

# 5. Load pretrained Silero VAD
model = load_silero_vad(onnx = True)

# 6. Detect speech regions
speech_timestamps = get_speech_timestamps(
    audio,
    model,
    sampling_rate=sample_rate
)

# 7. Display results
print("Detected speech regions:")

for i, segment in enumerate(speech_timestamps):
    start = segment["start"] / sample_rate
    end = segment["end"] / sample_rate

    print(f"Segment {i+1}: {start:.2f}s - {end:.2f}s")

print("\nTotal speech segments:", len(speech_timestamps))
