'''print("🔍 Checking dependencies...\n")

packages = {
    # Core
    "numpy": "NumPy",
    "scipy": "SciPy",
    "pandas": "Pandas",

    # PDF
    "pdfplumber": "PDFPlumber",
    "pypdfium2": "PyPDFium2",

    # NLP / ML
    "sklearn": "Scikit-learn",
    "keybert": "KeyBERT",
    "sentence_transformers": "Sentence-Transformers",
    "transformers": "Transformers",
    "torch": "PyTorch",

    # UI
    "streamlit": "Streamlit",

    # Rasa
    "rasa": "Rasa",
    "rasa_sdk": "Rasa SDK",
}

for module, name in packages.items():
    try:
        __import__(module)
        print(f"✅ {name} — OK")
    except Exception as e:
        print(f"❌ {name} — FAILED")
        print("   ", e)

print("\n✅ Dependency check completed.")'''

import subprocess

def ask_ollama(prompt):
    result = subprocess.run(
        ["ollama", "query", "llama2", prompt],
        capture_output=True,
        text=True
    )
    return result.stdout.strip()

answer = ask_ollama("Summarize Energy Statistics India 2025 in 2 lines")
print(answer)
