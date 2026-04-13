from modules.recorder_mic import record_mic
from modules.mixer import recorder
from modules.normalise import normalize_audio
from modules.transcribe import transcribe_audio
import time
from pathlib import Path
import os

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()

def test_input(mode, record_func):
    audio_path = f"data/audio/test_{mode}.wav"
    clean_path = f"data/clean_audio/test_{mode}_clean.wav"
    print(f"\n--- Testing Mode: {mode} ---")
    
    try:
        if mode == "mic_simple":
            print(f"🎙️ Recording {mode} (5s)...")
            record_func(duration=5, output_path=audio_path)
        else:
            print(f"🎙️ Recording {mode} (5s)...")
            recorder.start(mode, output_path=audio_path)
            time.sleep(5)
            recorder.stop()
        
        if not Path(audio_path).exists():
            print(f"❌ Failed: Audio file {audio_path} not created.")
            return

        print("🧹 Normalizing...")
        normalize_audio(audio_path, clean_path)
        
        print("📝 Transcribing...")
        if not SARVAM_API_KEY:
            raise RuntimeError("SARVAM_API_KEY is not set.")
        raw_text, detected_lang = transcribe_audio(clean_path, SARVAM_API_KEY)
        print(f"✅ Result: Lang={detected_lang}, Text=\"{raw_text}\"")
        
    except Exception as e:
        print(f"❌ Error in {mode}: {e}")

# 1. Mic Simple
test_input("mic_simple", record_mic)

# 2. Desktop Offline
test_input("offline", None)

# 3. Desktop System
test_input("system", None)

# 4. Desktop Mixed
test_input("mixed", None)

print("\n--- All 4 Input Tests Finished ---")
