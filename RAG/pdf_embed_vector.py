from sentence_transformers import SentenceTransformer
import chromadb
from pdf_chunk import all_chunks  # This runs extraction + chunking

# -----------------------
# 1️⃣ Load Model
# -----------------------
model = SentenceTransformer("all-mpnet-base-v2")

# -----------------------
# 2️⃣ Create Embeddings
# -----------------------
texts = [chunk["text"] for chunk in all_chunks]

embeddings = model.encode(
    texts,
    show_progress_bar=True,
    normalize_embeddings=True
)

# -----------------------
# 3️⃣ Create Persistent Chroma DB
# -----------------------
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="pdf_rag"
)

# -----------------------
# 4️⃣ Store in Vector DB
# -----------------------
for i, chunk in enumerate(all_chunks):
    collection.add(
        ids=[chunk["id"]],
        documents=[chunk["text"]],
        embeddings=[embeddings[i].tolist()],
        metadatas=[{
            "page": chunk["page"],
            "source": "india-state-owned-energy-enterprises.pdf"
        }]
    )

print("✅ Embeddings stored successfully!")