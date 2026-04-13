from google import genai
from pathlib import Path


def translate_to_english(
    text,
    google_api_key,
    output_path="data/transcript/english.txt"
):
    if not google_api_key:
        raise RuntimeError("? Please enter GOOGLE API Key in the sidebar.")

    client = genai.Client(api_key=google_api_key)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    prompt = f"""
You are a professional translator.

Task:
Translate the following transcript into clear, formal, professional English.

STRICT RULES:
- Do NOT add explanations.
- Do NOT add suggestions.
- Do NOT summarize.
- Do NOT modify meaning.
- Do NOT add extra sentences.
- Output ONLY the translated text.
- If the text is already in English, return it unchanged.

Transcript:
{text}
"""

    response = client.models.generate_content(
        model="gemini-1.5-flash",
        contents=prompt,
        config={
            "temperature": 0.0,
        }
    )

    english_text = response.text.strip()

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(english_text)

    return english_text

