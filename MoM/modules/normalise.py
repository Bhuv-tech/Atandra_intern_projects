import soundfile as sf
import numpy as np
import librosa
from pathlib import Path

def normalize_audio(
    input_path,
    output_path="data/clean_audio/mic_clean.wav",
    target_sr=16000
):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Load audio
    audio, sr = sf.read(input_path)

    # Stereo → Mono
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    # Resample
    if sr != target_sr:
        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=target_sr
        )

    # Normalize volume
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    # Float → Int16
    audio_int16 = (audio * 32767).astype(np.int16)

    sf.write(
        output_path,
        audio_int16,
        target_sr,
        subtype="PCM_16"
    )

    print(f"✅ Normalized audio saved → {output_path}")
    return output_path
