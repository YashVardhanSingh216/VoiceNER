
import numpy as np
from scipy.io import wavfile
from scipy.io.wavfile import write
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "audio" / "audio.wav"
OUTPUT_PATH = BASE_DIR / "audio" / "normalized_audio.wav"


def normalize_audio(input_path, output_path):

    input_path = Path(input_path)
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    sample_rate, audio = wavfile.read(input_path)

    print("Original dtype:", audio.dtype)
    print("Original maximum:", np.max(np.abs(audio)))

    print("Before normalization")
    print("Sample rate:", sample_rate)
    print("Data type:", audio.dtype)
    print("Maximum amplitude:", np.max(audio))
    print("Minimum amplitude:", np.min(audio))

    time = np.arange(len(audio)) / sample_rate
    plt.figure(figsize=(14, 4))
    plt.plot(time, audio)
    plt.title("Before Normalization")
    plt.show()

    # Convert int16 to float32
    audio_float = audio.astype(np.float32)

    # Normalize amplitude
    audio_normalized = audio_float / 32768.0

    print("\nAfter normalization:")
    print("Data type:", audio_normalized.dtype)
    print("Maximum amplitude:", np.max(np.abs(audio_normalized)))
    print("Minimum amplitude:", np.min(audio_normalized))
    print("Shape:", audio_normalized.shape)

    time = np.arange(len(audio_normalized)) / sample_rate
    plt.figure(figsize=(14, 4))
    plt.plot(time, audio_normalized)
    plt.title("After Normalization")
    plt.show()

    # Save normalized audio
    write(
        str(output_path),
        sample_rate,
        audio_normalized
    )

    print("\nNormalized audio saved successfully!")

    return sample_rate, audio_normalized


if __name__ == "__main__":
    normalize_audio(INPUT_PATH, OUTPUT_PATH)
