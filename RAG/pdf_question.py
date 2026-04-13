from sentence_transformers import SentenceTransformer
import chromadb
from huggingface_hub import login
import os

hf_token = os.getenv("HUGGINGFACE_TOKEN", "").strip()
if hf_token:
    login(hf_token)
model = SentenceTransformer("all-mpnet-base-v2")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("pdf_rag")

# print(collection.get(limit=50),"collections....")

query = "whom did the author thank for their valuable comments and recommendations ?"

query_embedding = model.encode(
    [query],
    normalize_embeddings=True
)

results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=5
)

retrieved_docs = results["documents"][0]
