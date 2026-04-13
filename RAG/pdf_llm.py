import os
from google import genai
from pdf_question import query, retrieved_docs

# Create client with API key from environment
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Build context
context = "\n\n".join(retrieved_docs)

prompt = f"""
You are an expert financial research assistant.

Answer the QUESTION using ONLY the information provided in the CONTEXT.

Guidelines:
- Use only the provided context as your knowledge source.
- Do not use outside knowledge.
- Do not assume or fabricate missing information.
- If the answer is not present in the context, say:
  "The answer is not available in the provided document."
- Choose the most appropriate format for the answer.
  (It may be an explanation, steps, formula, structured breakdown, or summary — decide based on the question.)

Focus on clarity, completeness, and accuracy.

----------------------
CONTEXT:
{context}
----------------------

QUESTION:
{query}

ANSWER:
"""

response = client.models.generate_content(
    model="gemini-2.5-pro",
    contents=prompt,
    config={
        "temperature": 0.5,
        "top_p" : 0.2
    }
)

print(response.text)