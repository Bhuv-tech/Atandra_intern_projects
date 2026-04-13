from modules.recorder_mic import record_mic
from modules.normalise import normalize_audio
from modules.transcribe import transcribe_audio
from pathlib import Path
import os

# --- API KEYS ---
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()

# 1. Record Audio
print("🎙️ Starting recording (5 seconds)...")
record_mic(duration=5)

# 2. Normalize
print("🧹 Normalizing audio...")
normalize_audio("data/audio/mic.wav", "data/clean_audio/mic_clean.wav")

# 3. Transcribe
print("📝 Transcribing with Sarvam...")
try:
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set.")
    raw_text, detected_lang = transcribe_audio("data/clean_audio/mic_clean.wav", SARVAM_API_KEY)
    print(f"✅ Transcription done (Lang: {detected_lang})")
    print("\n📝 Raw Transcript:\n")
    print(raw_text)
except Exception as e:
    print(f"❌ Transcription failed: {e}")

print("\n--- Test Finished ---")
