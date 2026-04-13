from modules.transcribe import transcribe_audio
import os

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()

files = [
    "data/audio/test_mic_simple.wav",
    "data/audio/test_offline.wav",
    "data/audio/test_system.wav",
    "data/audio/test_mixed.wav"
]

print("--- Transcribing recorded files ---")
for f in files:
    if os.path.exists(f):
        print(f"\nProcessing: {f}")
        try:
            # We'll normalize again just to be sure
            from modules.normalise import normalize_audio
            clean_path = f.replace("audio", "clean_audio").replace(".wav", "_clean.wav")
            normalize_audio(f, clean_path)
            
            if not SARVAM_API_KEY:
                raise RuntimeError("SARVAM_API_KEY is not set.")
            raw_text, detected_lang = transcribe_audio(clean_path, SARVAM_API_KEY)
            print(f"File: {f}")
            print(f"Detected Lang: {detected_lang}")
            print(f"Transcript: {raw_text}")
        except Exception as e:
            print(f"Error processing {f}: {e}")
    else:
        print(f"\nFile not found: {f}")
