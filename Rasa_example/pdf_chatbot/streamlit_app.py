import os
import uuid

import requests
import streamlit as st


RASA_WEBHOOK_URL = os.getenv("RASA_WEBHOOK_URL", "http://localhost:5005/webhooks/rest/webhook")
UPLOAD_DIR = "C:/Users/bhuva/OneDrive/Desktop/Atandra_Internship/Rasa_example/pdf_chatbot/uploaded_pdfs"


st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("PDF Chatbot")
st.caption("Ask anything. I answer from your uploaded PDF when relevant, otherwise I answer normally.")


if "chat" not in st.session_state:
    st.session_state.chat = []
if "sender_id" not in st.session_state:
    st.session_state.sender_id = f"streamlit-{uuid.uuid4()}"
if "last_uploaded_key" not in st.session_state:
    st.session_state.last_uploaded_key = None


st.sidebar.header("Upload File")
uploaded_file = st.sidebar.file_uploader("Choose a PDF", type=["pdf"])

if uploaded_file:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    unique_name = f"{uuid.uuid4()}_{uploaded_file.name}"
    full_path = os.path.join(UPLOAD_DIR, unique_name)
    with open(full_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.sidebar.success(f"File uploaded: {uploaded_file.name}")

    upload_key = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.last_uploaded_key != upload_key:
        st.session_state.last_uploaded_key = upload_key
        ext = os.path.splitext(uploaded_file.name.lower())[1]
        if ext == ".pdf":
            auto_prompt = "Give me a brief summary of this document"
        else:
            auto_prompt = "Give me a brief summary of this document"
        
        try:
            with st.spinner("Processing..."):
                response = requests.post(
                    RASA_WEBHOOK_URL,
                    json={
                        "sender": st.session_state.sender_id,
                        "message": auto_prompt
                        },
                    timeout=60,
            )
            response.raise_for_status()
            rasa_reply = response.json()
            if rasa_reply:
                texts = [msg.get("text", "") for msg in rasa_reply if msg.get("text")]
                auto_answer = "\n".join(texts) if texts else "Rasa returned no text response."
            else:
                auto_answer = "No response from Rasa."
        except requests.exceptions.ConnectionError:
            auto_answer = "Cannot connect to Rasa server. Make sure Rasa is running on port 5005."
        except requests.exceptions.Timeout:
            auto_answer = "Request timed out while generating file summary."
        except Exception as e:
            auto_answer = f"Error while generating file summary: {str(e)}"

        st.session_state.chat.append({"role": "assistant", "content": auto_answer})


for message in st.session_state.chat:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_input = st.chat_input("Ask a question...")

if user_input:
    st.session_state.chat.append({
        "role": "user",
        "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    try:
        response = requests.post(
            RASA_WEBHOOK_URL,
            json={
                "sender": st.session_state.sender_id,
                "message": user_input
                },
            timeout=60,
        )
        response.raise_for_status()
        rasa_reply = response.json()

        if rasa_reply:
            texts = [msg.get("text", "") for msg in rasa_reply if msg.get("text")]
            answer = "\n".join(texts) if texts else "Rasa returned no text response."
        else:
            answer = "No response from Rasa."

    except requests.exceptions.ConnectionError:
        answer = "Cannot connect to Rasa server. Make sure Rasa is running on port 5005."
    except requests.exceptions.Timeout:
        answer = "Request timed out. Please try again."
    except Exception as e:
        answer = f"Error: {str(e)}"

    st.session_state.chat.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)
