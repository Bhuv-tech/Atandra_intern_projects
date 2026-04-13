import fitz  # PyMuPDF
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter



def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []

    for page_number, page in enumerate(doc):
        text = page.get_text("text")

        pages.append({
            "page": page_number + 1,
            "text": text
        })

    return pages




def clean_text(text):

    # Fix hyphen line breaks (word-\nword)
    text = re.sub(r'(\w+)-\n(\w+)', r'\1-\2', text)

    # Fix broken sentences split by newline
    text = re.sub(r'\n(?=\w)', ' ', text)

    # Normalize multiple spaces
    text = re.sub(r'[ \t]+', ' ', text)

    # Keep paragraph spacing clean
    text = re.sub(r'\n\s*\n+', '\n\n', text)

    return text.strip()


pdf_path = "C:/Users/bhuva/OneDrive/Desktop/india-state-owned-energy-enterprises.pdf"

# Extract pages
pages = extract_text(pdf_path)


# Create splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

all_chunks = []

# Clean + Chunk per page
for page in pages:
    cleaned_page_text = clean_text(page["text"])

    chunks = splitter.split_text(cleaned_page_text)

    for i, chunk in enumerate(chunks):
        all_chunks.append({
            "id": f"page_{page['page']}_chunk_{i}",
            "text": chunk,
            "page": page["page"]
        })


