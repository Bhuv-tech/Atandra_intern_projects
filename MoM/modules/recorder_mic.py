import sounddevice as sd
import soundfile as sf
import numpy as np
from pathlib import Path


def record_mic(
    duration=10,
    output_path="data/audio/mic.wav",
    device=None
):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Hardware format (match system mic)
    samplerate = 48000
    channels = 2

    print("🎙️ Recording microphone...")

    recording = sd.rec(
        int(duration * samplerate),
        samplerate=samplerate,
        channels=channels,
        dtype="float32",
        device=device
    )
    sd.wait()

    # -------------------------
    # Convert to mono
    # -------------------------
    mono = np.mean(recording, axis=1)

    # -------------------------
    # Downsample & Normalize (High Quality)
    # -------------------------
    import librosa
    target_sr = 16000
    if samplerate != target_sr:
        mono_16k = librosa.resample(mono, orig_sr=samplerate, target_sr=target_sr)
    else:
        mono_16k = mono

    # Peak normalize
    peak = np.max(np.abs(mono_16k))
    if peak > 0:
        mono_16k = mono_16k / peak

    sf.write(
        output_path,
        mono_16k,
        target_sr,
        subtype="PCM_16"
    )

    print(f"✅ Mic audio saved → {output_path}")
    return output_path
