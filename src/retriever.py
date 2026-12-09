import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"
COLLECTION_NAME = "cpns2026"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

model = SentenceTransformer(MODEL_NAME)
client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_collection(COLLECTION_NAME)


def search(question, k=4):
    """Mencari k chunk yang paling relevan dengan pertanyaan."""
    query_embedding = model.encode([question]).tolist()
    result = collection.query(query_embeddings=query_embedding, n_results=k)

    hits = []
    for doc, meta, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append({"text": doc, "source": meta["source"], "page": meta["page"], "distance": distance})
    return hits


if __name__ == "__main__":
    question = input("Pertanyaan: ")
    for hit in search(question):
        print(f"\n[{hit['source']} hal. {hit['page']}] (jarak: {hit['distance']:.3f})")
        print(hit["text"][:300], "...")