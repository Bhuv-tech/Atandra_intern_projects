# app.py
import os
from pathlib import Path
from datetime import datetime
import streamlit as st
import json
import pandas as pd

# -------------------------
# Custom modules
# -------------------------
from modules.transcribe import transcribe_audio
from modules.translate import translate_to_english
from modules.mom_generator import generate_mom
from modules.pdf_generator import generate_pdf
from modules.mixer import recorder

# -------------------------
# Setup folders and logs
# -------------------------
AUDIO_FOLDER = Path("data/audio")
CLEAN_AUDIO_FOLDER = Path("data/clean_audio")
PDF_FOLDER = Path("output")
LOG_FILE = Path("user_logs.csv")

for folder in [AUDIO_FOLDER, CLEAN_AUDIO_FOLDER, PDF_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

if not LOG_FILE.exists():
    pd.DataFrame(columns=["username", "audio_file", "timestamp"]).to_csv(LOG_FILE, index=False)

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="🎙️ MoM Generator", layout="wide")
st.title("🎙️ MoM Generator (MIC / Upload)")

# -------------------------
# Sidebar: User info
# -------------------------
st.sidebar.header("👤 User Info & Settings")
username_input = st.sidebar.text_input("Enter your name")
sarvam_api_key_input = st.sidebar.text_input("Sarvam API Key", type="password")
google_api_key_input = st.sidebar.text_input("Google Gemini API Key", type="password")

if st.sidebar.button("✅ Submit User Info"):
    if username_input.strip() and sarvam_api_key_input.strip() and google_api_key_input.strip():
        st.session_state["username"] = username_input.strip()
        st.session_state["sarvam_api_key"] = sarvam_api_key_input.strip()
        st.session_state["google_api_key"] = google_api_key_input.strip()
        st.success(f"Hello {st.session_state['username']}! User info submitted.")
    else:
        st.warning("Please enter all required fields (Name, Sarvam API, Google API).")

if "username" not in st.session_state or "sarvam_api_key" not in st.session_state or "google_api_key" not in st.session_state:
    st.info("Enter your name and API keys in the sidebar, then click Submit to continue.")
    st.stop()

username = st.session_state["username"]
sarvam_api_key = st.session_state["sarvam_api_key"]
google_api_key = st.session_state["google_api_key"]

st.markdown("---")

# -------------------------
# Audio Input: Selection
# -------------------------
st.header("📥 Choose Input Method")

input_choice = st.radio(
    "Choose how you want to provide audio:",
    ["Upload", "Microphone", "System Audio"],
    format_func=lambda x: {
        "Upload": "📁 Upload Audio File",
        "Microphone": "🎙️ Microphone Recording",
        "System Audio": "🔊 System Audio Only (Zoom/Meet/YouTube)"
    }[x],
    horizontal=True
)

st.markdown("---")

if input_choice == "Upload":
    st.subheader("📁 Upload File")
    uploaded_file = st.file_uploader("Select a .wav file", type=["wav"])
    if uploaded_file:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("last_uploaded_id") != file_id:
            audio_path = AUDIO_FOLDER / f"{username}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_upload.wav"
            with open(audio_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success(f"✅ Uploaded audio saved → {audio_path}")
            st.session_state["audio_path"] = str(audio_path)
            st.session_state["last_uploaded_id"] = file_id

elif input_choice == "Microphone":
    st.subheader("🎙️ Microphone Recording")
    recorded_audio = st.audio_input("Record via Microphone")
    if recorded_audio:
        audio_id = f"mic_{len(recorded_audio.getbuffer())}"
        if st.session_state.get("last_recorded_id") != audio_id:
            audio_path = AUDIO_FOLDER / f"{username}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_mic.wav"
            with open(audio_path, "wb") as f:
                f.write(recorded_audio.getbuffer())
            
            from modules.normalise import normalize_audio
            clean_audio_path = CLEAN_AUDIO_FOLDER / audio_path.name
            normalize_audio(str(audio_path), str(clean_audio_path))
            
            st.success(f"✅ Mic recording saved & normalized → {clean_audio_path}")
            st.session_state["audio_path"] = str(clean_audio_path)
            st.session_state["last_recorded_id"] = audio_id

            # Update logs
            log_df = pd.read_csv(LOG_FILE)
            log_df = pd.concat([log_df, pd.DataFrame([{
                "username": username,
                "audio_file": str(clean_audio_path),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }])])
            log_df.to_csv(LOG_FILE, index=False)

elif input_choice == "System Audio":
    st.subheader("🔊 System Audio Only")
    st.info("Captures sound from your browser, Zoom, or other apps using WASAPI Loopback.")
    
    if "is_recording" not in st.session_state:
        st.session_state["is_recording"] = False

    col1, col2 = st.columns(2)
    with col1:
        if not st.session_state["is_recording"]:
            if st.button("🔴 Start System Capture", use_container_width=True):
                try:
                    temp_audio = AUDIO_FOLDER / f"{username}_system_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
                    recorder.start("system", str(temp_audio)) # Forced to system mode
                    st.session_state["is_recording"] = True
                    st.session_state["temp_audio_path"] = str(temp_audio)
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to start: {e}")
        else:
            st.warning("⏱️ System Recording in progress...")

    with col2:
        if st.session_state["is_recording"]:
            if st.button("⏹️ Stop Capture", use_container_width=True, type="primary"):
                final_path = recorder.stop()
                st.session_state["is_recording"] = False
                if final_path:
                    st.success(f"✅ System audio saved: {final_path}")
                    st.session_state["audio_path"] = final_path
                    
                    # Update logs
                    log_df = pd.read_csv(LOG_FILE)
                    log_df = pd.concat([log_df, pd.DataFrame([{
                        "username": username,
                        "audio_file": final_path,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }])])
                    log_df.to_csv(LOG_FILE, index=False)
                st.rerun()

st.markdown("---")

# -------------------------
# Display user logs
# -------------------------
st.header("📂 Your Recording Logs")
log_df = pd.read_csv(LOG_FILE)
user_logs = log_df[log_df["username"] == username].sort_values("timestamp", ascending=False)
st.dataframe(user_logs)

# -------------------------
# Transcribe with Sarvam
# -------------------------
st.header("📝 Transcribe")
if st.session_state.get("audio_path"):
    st.write(f"👉 **Target File**: `{Path(st.session_state['audio_path']).name}`")
    if st.button("🚀 Transcribe Audio (Sarvam)"):
        with st.spinner("Transcribing audio with Sarvam..."):
            try:
                raw_text, detected_lang = transcribe_audio(
                    st.session_state["audio_path"],
                    sarvam_api_key
                )
                st.session_state["raw_text"] = raw_text
                st.success(f"✅ Transcription done (Detected: {detected_lang})")
            except Exception as exc:
                st.error(f"❌ Transcription failed: {exc}")

if st.session_state.get("raw_text"):
    st.text_area("📝 Raw Transcript", value=st.session_state["raw_text"], height=200)

# -------------------------
# Translate to English
# -------------------------
st.header("🌍 Translate to English")
if st.session_state.get("raw_text") and st.button("🌐 Translate to English"):
    with st.spinner("Translating with Gemini..."):
        english_text = translate_to_english(
            st.session_state["raw_text"],
            google_api_key,
            output_path="data/transcript/english.txt"
        )
        st.session_state["english_text"] = english_text
        st.success("✅ English translation done")
        st.text_area("🌍 English Transcript", key="english_text", height=200)

# -------------------------
# Generate MoM & PDF
# -------------------------
st.header("📄 Generate MoM PDF")
if st.session_state.get("english_text"):
    if st.button("✨ Generate MoM"):
        with st.spinner("Generating MoM with Gemini..."):
            try:
                sections = generate_mom(st.session_state["english_text"], google_api_key)
                st.session_state["mom_sections"] = sections
                st.success("✅ MoM sections generated!")
            except Exception as e:
                st.error(f"❌ MoM Generation failed: {e}")

if st.session_state.get("mom_sections"):
    # Allow user to edit the JSON
    mom_json = json.dumps(st.session_state["mom_sections"], indent=2)
    edited_json = st.text_area("📝 Edit MoM JSON (Advanced)", value=mom_json, height=300)
    
    if st.button("🖨️ Create PDF"):
        with st.spinner("Creating PDF..."):
            try:
                current_mom = json.loads(edited_json)
                pdf_file = PDF_FOLDER / f"MoM_{username}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                generate_pdf(current_mom, str(pdf_file))
                
                st.success(f"✅ PDF saved → {pdf_file}")
                with open(pdf_file, "rb") as f:
                    st.download_button("⬇️ Download MoM PDF", f, file_name=pdf_file.name)
            except json.JSONDecodeError:
                st.error("❌ Invalid JSON format. Please check your edits.")
            except Exception as e:
                st.error(f"❌ PDF Creation failed: {e}")
