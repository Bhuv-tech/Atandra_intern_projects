import os
import sys
import numpy as np
from modules.transcribe import transcribe_audio
import whisper
import json

# --- API KEYS ---
# Set `SARVAM_API_KEY` in your environment (or in `.env`, not committed).
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()

def calculate_levenshtein(s1, s2):
    if len(s1) < len(s2):
        return calculate_levenshtein(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]

def calculate_wer(reference, hypothesis):
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 1.0 if hyp_words else 0.0
    distance = calculate_levenshtein(ref_words, hyp_words)
    return distance / len(ref_words)

def calculate_cer(reference, hypothesis):
    if not reference:
        return 1.0 if hypothesis else 0.0
    distance = calculate_levenshtein(reference, hypothesis)
    return distance / len(reference)

def compare_audio(audio_path, reference_path=None):
    print(f"\n🔍 Comparing Accuracy for: {audio_path}")
    
    # 1. Sarvam Transcription
    print("🚀 Transcribing with Sarvam...")
    try:
        if not SARVAM_API_KEY:
            raise RuntimeError("SARVAM_API_KEY is not set.")
        sarvam_text, sarvam_lang = transcribe_audio(audio_path, SARVAM_API_KEY)
        print(f"✅ Sarvam ({sarvam_lang}): {sarvam_text}")
    except Exception as e:
        print(f"❌ Sarvam failed: {e}")
        sarvam_text = ""

    # 2. Get Reference Text
    reference_text = ""
    if reference_path and os.path.exists(reference_path):
        with open(reference_path, "r", encoding="utf-8") as f:
            reference_text = f.read().strip()
        print(f"📖 Reference (from file): {reference_text}")
    else:
        # Fallback to Whisper for a rough idea (Not recommended for high accuracy)
        print("🌬️ Transcribing with Whisper (Base model) as fallback baseline...")
        try:
            model = whisper.load_model("base")
            result = model.transcribe(audio_path)
            reference_text = result["text"].strip()
            print(f"✅ Whisper (Baseline): {reference_text}")
        except Exception as e:
            print(f"❌ Whisper failed: {e}")

    # 3. Accuracy Calculation
    if sarvam_text and reference_text:
        wer = calculate_wer(reference_text, sarvam_text)
        cer = calculate_cer(reference_text, sarvam_text)
        
        print("\n📈 Accuracy Metrics (Sarvam vs Reference):")
        print(f"   - Word Error Rate (WER): {wer:.2%}")
        print(f"   - Char Error Rate (CER): {cer:.2%}")
        print(f"   - Similarity score: {max(0, 1 - cer):.2%}")
        print("\n💡 NOTE: WER > 100% means many insertions/misreads. Lower is better (0% is perfect).")
    else:
        print("\n⚠️ Could not calculate metrics (missing script or reference).")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python compare_accuracy.py <audio_file> [reference_txt_file]")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    ref_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    if os.path.exists(audio_file):
        compare_audio(audio_file, ref_file)
    else:
        print(f"File not found: {audio_file}")
