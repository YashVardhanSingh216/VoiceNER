
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import torch
import soundfile as sf
import io
import numpy as np
import re
from transformers import pipeline
from pathlib import Path
from scipy.signal import resample_poly
from math import gcd
from backend.ner_model import extract_entities
import webrtcvad

app = FastAPI(title="Voice-Based NER API")


class TextRequest(BaseModel):
    text: str


# ---------------- CONFIGURATION ----------------

MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB
MAX_DURATION = 600                # 10 minutes
ALLOWED_EXTENSIONS = {".wav", ".flac", ".ogg"}

device = 0 if torch.cuda.is_available() else -1

# Load Whisper once
asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base",
    device=device
)


# ---------------- HOME ----------------

@app.get("/")
def home():
    return {"message": "Voice NER API is running!"}


# ---------------- TEXT NER ----------------

@app.post("/extract-entities")
def predict_text(request: TextRequest):

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text input cannot be empty."
        )

    entities = extract_entities(text)

    return {
        "input_text": text,
        "entities": entities
    }


# ---------------- AUDIO NER ----------------

def preprocess_audio(audio, sample_rate):

    # Validate empty audio

    if audio.size == 0:
        raise ValueError("Audio file is empty.")

    if audio.ndim != 1:
        raise ValueError("Invalid audio channel configuration.")

    # Validate sample rate
    if sample_rate < 8000 or sample_rate > 96000:
        raise ValueError("Unsupported sample rate.")

    # Convert stereo/multichannel audio to mono
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    # Ensure float32
    audio = audio.astype(np.float32)

    # Check for invalid values
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    # Resample to 16 kHz
    target_sample_rate = 16000

    if sample_rate != target_sample_rate:

        divisor = gcd(sample_rate, target_sample_rate)

        up = target_sample_rate // divisor
        down = sample_rate // divisor

        audio = resample_poly(audio, up, down)

    return audio.astype(np.float32), target_sample_rate

# ---------------------- DETECT SPEECH USING WebRTC VAD--------------------------

def detect_speech(audio, sample_rate=16000, aggressiveness=2):

    """
    Detect speech using WebRTC VAD.

    Returns:
        speech_detected: Whether sufficient speech was found.
        speech_duration: Total duration of detected speech.
        speech_ratio: Fraction of audio frames classified as speech.
    """

    # WebRTC VAD requires 16-bit PCM audio
    audio = np.clip(audio, -1.0, 1.0)

    pcm_audio = (audio * 32767).astype(np.int16)

    vad = webrtcvad.Vad(aggressiveness)

    # WebRTC supports 10, 20, or 30 ms frames.
    frame_duration_ms = 30
    frame_size = int(sample_rate * frame_duration_ms / 1000)

    total_frames = len(pcm_audio) // frame_size

    if total_frames == 0:
        return False, 0.0, 0.0

    speech_frames = 0

    for i in range(total_frames):

        start = i * frame_size
        end = start + frame_size

        frame = pcm_audio[start:end]

        frame_bytes = frame.tobytes()

        if vad.is_speech(frame_bytes, sample_rate):
            speech_frames += 1

    speech_duration = (
        speech_frames * frame_duration_ms / 1000
    )

    speech_ratio = speech_frames / total_frames

    # Require at least 0.3 seconds of detected speech
    speech_detected = (
        speech_duration >= 0.3
        and speech_ratio >= 0.01
    )

    return speech_detected, speech_duration, speech_ratio



@app.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)):

    # 1. Validate filename and extension
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported audio format. Please upload WAV, FLAC, or OGG."
        )

    # 2. Read uploaded file
    audio_bytes = await file.read()

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded audio file is empty."
        )

    # 3. Check file size
    if len(audio_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum allowed size is 25 MB."
        )

    # 4. Decode and preprocess audio
    try:
        audio, sample_rate = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32"
        )

        audio, sample_rate = preprocess_audio(
            audio,
            sample_rate
        )

    except (sf.LibsndfileError, RuntimeError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Unable to read audio. The file may be corrupted or invalid."
        )

    # 5. Validate audio
    if audio.size == 0 or not np.isfinite(audio).all():
        raise HTTPException(
            status_code=400,
            detail="Audio contains invalid data."
        )

    # 6. Check duration
    duration = len(audio) / sample_rate

    if duration > MAX_DURATION:
        raise HTTPException(
            status_code=413,
            detail="Audio is too long. Maximum duration is 10 minutes."
        )

    # 7. Detect silence / extremely low volume
    # Detect actual speech activity
    speech_detected, speech_duration, speech_ratio = detect_speech(
        audio,
        sample_rate
    )

    if not speech_detected:
        raise HTTPException(
            status_code=422,
            detail="No speech detected. Please speak and try again."
        )

    # 8. Speech recognition using Whisper
    try:
        result = asr({
            "raw": audio,
            "sampling_rate": sample_rate
        })

        transcription = result.get("text", "").strip()

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Speech recognition failed. Please try again."
        )

    # 9. Validate Whisper transcription
    words = transcription.split()

    numeric_tokens = sum(
        bool(re.fullmatch(r"\d+(?:[-.,]\d+)*", word))
        for word in words
    )

    if not transcription or (
        len(words) >= 5 and numeric_tokens / len(words) > 0.5
    ):
        raise HTTPException(
            status_code=422,
            detail="No clear speech detected. Please record again."
        )
    
    # 10. Extract entities using DistilBERT
    try:
        entities = extract_entities(transcription)

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Entity extraction failed. Please try again."
        )

    # 11. Return response
    return {
        "filename": file.filename,
        "transcription": transcription,
        "duration_seconds": round(duration, 2),
        "entities": entities
    }
