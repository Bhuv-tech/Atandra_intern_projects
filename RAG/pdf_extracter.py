import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter

def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    full_text = ""
    

    for page_number, page in enumerate(doc):
        text = page.get_text("text")  # plain text mode
        full_text += f"\n\n--- Page {page_number+1} ---\n\n"
        full_text += text
       
    return full_text

import re

def clean_text(text):
    
    # 1. Fix hyphen line breaks (e.g., word-\nword)
    text = re.sub(r'(\w+)-\n(\w+)', r'\1-\2', text)

    # 2. Fix broken URLs and domain splits
    text = re.sub(r'\n(?=\w)', ' ', text)

    # 3. Normalize multiple spaces
    text = re.sub(r'[ \t]+', ' ', text)

    # 4. Keep double newlines as paragraph separators
    text = re.sub(r'\n\s*\n+', '\n\n', text)

    return text.strip()


pdf_path = "C:/Users/bhuva/OneDrive/Desktop/india-state-owned-energy-enterprises.pdf"
text = extract_text(pdf_path)
cleaned_text = clean_text(text)

print(cleaned_text)  # Print first 3000 characters to inspect

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

all_chunks = []

for page in text:
    chunks = splitter.split_text(page["text"])
    
    for i, chunk in enumerate(chunks):
        all_chunks.append({
            "id": f"page_{page['page']}_chunk_{i}",
            "text": chunk,
            "page": page["page"]
        })

print(f"Total chunks created: {len(all_chunks)}")
print(all_chunks[2])  # Print the first chunk to inspect