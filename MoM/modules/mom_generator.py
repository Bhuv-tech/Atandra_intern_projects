import json
import re
from google import genai

def generate_mom(transcript: str, api_key: str):
    """
    Generates a MoM sections dictionary from English transcript
    using Gemini API.
    """

    if not api_key:
        raise RuntimeError(
            "❌ Google API key missing. "
            "Please enter it in the sidebar."
        )

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are an AI assistant that generates Minutes of Meeting (MoM).

CRITICAL RULES:
- ONLY use information EXPLICITLY present in the transcript.
- DO NOT assume, infer, or invent any details.
- If something is not mentioned, write: "Not mentioned in the recording".
- Keep wording close to what was spoken.

STRICT JSON FORMAT ONLY:

{{
  "title": "Meeting Title",
  "date": "Meeting Date",
  "participants": ["Participant 1", "Participant 2"],
  "agenda": ["Agenda item 1"],
  "discussion": [["1", "Discussion point"]],
  "decisions": [["1", "Decision"]],
  "actions": [["1", "Action item", "Owner"]]
}}

Transcript:
{transcript}
"""

    response = client.models.generate_content(
        model="gemini-1.5-flash",
        contents=prompt
    )

    raw_text = response.text.strip()

    # Extract JSON between ```json and ``` or just {}
    json_match = re.search(r'(\{.*\})', raw_text, re.DOTALL)
    if json_match:
        raw_text = json_match.group(1)

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as e:
        # Safe fallback with detailed error in discussion
        return {
            "title": "Meeting Minutes (Parsing fallback)",
            "date": "Not mentioned in the recording",
            "participants": [],
            "agenda": [],
            "discussion": [["1", f"Error parsing JSON: {e}\n\nRaw text:\n{raw_text}"]],
            "decisions": [],
            "actions": []
        }
