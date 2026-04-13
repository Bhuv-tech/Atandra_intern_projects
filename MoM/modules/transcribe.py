from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from sarvamai import SarvamAI
from sarvamai.errors.forbidden_error import ForbiddenError

# Initialize SarvamAI client once
# You can pass the API key from Streamlit sidebar or environment variable
def get_sarvam_client(api_key: str):
    if not api_key:
        raise RuntimeError("Sarvam API key missing. Please provide it.")
    return SarvamAI(api_subscription_key=api_key)

def _to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    return np.mean(audio, axis=1)

def _resample_to_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    target_sr = 16000
    if sample_rate == target_sr:
        return audio
    return librosa.resample(audio, orig_sr=sample_rate, target_sr=target_sr)

def _prepare_audio_for_sarvam(audio_path: str) -> str:
    src = Path(audio_path)
    prepared_dir = Path("data/clean_audio")
    prepared_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = prepared_dir / f"{src.stem}_sarvam.wav"

    audio, sample_rate = sf.read(str(src), dtype="float32")
    mono_audio = _to_mono(audio)
    resampled_audio = _resample_to_16k(mono_audio, sample_rate)
    clipped_audio = np.clip(resampled_audio, -1.0, 1.0)

    # Write deterministic, API-safe WAV: mono, 16kHz, PCM 16-bit.
    sf.write(str(prepared_path), clipped_audio, 16000, subtype="PCM_16")
    return str(prepared_path)


def _chunk_audio(audio: np.ndarray, sample_rate: int, max_seconds: float = 29.0):
    chunk_size = int(sample_rate * max_seconds)
    if chunk_size <= 0:
        raise ValueError("Invalid chunk size calculated for audio splitting.")
    for start in range(0, len(audio), chunk_size):
        yield audio[start : start + chunk_size]


def transcribe_audio(audio_path: str, sarvam_api_key: str, output_path="data/transcript/raw.txt"):
    """
    Transcribe audio using SarvamAI.

    Returns:
        transcript (str): transcribed text
        detected_language (str): detected language code (BCP-47)
    """

    # Create output folder if not exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    client = get_sarvam_client(sarvam_api_key)
    prepared_audio_path = _prepare_audio_for_sarvam(audio_path)

    prepared_audio, sample_rate = sf.read(prepared_audio_path, dtype="float32")

    transcripts = []
    language_votes = []
    for idx, chunk in enumerate(_chunk_audio(prepared_audio, sample_rate, max_seconds=29.0), start=1):
        chunk_path = Path("data/clean_audio") / f"{Path(prepared_audio_path).stem}_chunk_{idx:04d}.wav"
        sf.write(str(chunk_path), chunk, sample_rate, subtype="PCM_16")

        # Current SDK method is transcribe (not convert).
        # language_code="unknown" enables auto-detection.
        with open(chunk_path, "rb") as audio_file:
            try:
                result = client.speech_to_text.transcribe(
                    file=(chunk_path.name, audio_file, "audio/wav"),
                    language_code="unknown",
                    input_audio_codec="wav",
                )
            except ForbiddenError as exc:
                detail = None
                if hasattr(exc, "body") and isinstance(exc.body, dict):
                    detail = exc.body.get("detail")
                reason = detail or "Forbidden request from Sarvam API."
                raise RuntimeError(
                    f"Sarvam API access denied: {reason} "
                    "Please verify your active Sarvam subscription and key."
                ) from exc

        transcripts.append(result.transcript.strip())
        if result.language_code:
            language_votes.append(result.language_code)

    transcript = "\n".join([t for t in transcripts if t])
    detected_language = language_votes[0] if language_votes else "unknown"

    # Save transcript locally
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    print(f"Detected language: {detected_language}")
    print(f"Transcript saved -> {output_path}")

    return transcript, detected_language
