import os
import logging
from dotenv import load_dotenv
from embeddings.chroma_store import ChromaStoreManager

logging.basicConfig(level=logging.INFO)
load_dotenv()

def force_reset_sync():
    print("🚀 Forcing ChromaDB Reset and Sync...")
    store = ChromaStoreManager()
    
    # Passing reset=True will delete the old collection and re-embed everything
    result = store.sync_chunks(reset=True)
    
    print(f"✅ Sync Complete: {result['chunks_total']} chunks indexed.")
    print(f"📂 Collection: {result['collection']}")

if __name__ == "__main__":
    force_reset_sync()
