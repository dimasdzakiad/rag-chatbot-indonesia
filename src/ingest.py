from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
DB_DIR = "chroma_db"
COLLECTION_NAME = "cpns2026"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 800   # jumlah karakter per chunk
OVERLAP = 100      # tumpang tindih antar chunk
BATCH_SIZE = 500   # jumlah chunk yang disimpan sekali kirim


def read_pdf(path):
    """Membaca PDF, mengembalikan list (nomor_halaman, teks)."""
    reader = PdfReader(path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())  # rapikan spasi dan baris baru
        if text:
            pages.append((number, text))
    return pages


def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """Memotong teks menjadi potongan berukuran tetap dengan overlap."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def main():
    print("Memuat model embedding...")
    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)  # mulai bersih tiap ingest
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    for pdf in DATA_DIR.glob("*.pdf"):
        print(f"Memproses {pdf.name}")
        ids, docs, metas = [], [], []

        for page_number, text in read_pdf(pdf):
            for index, chunk in enumerate(chunk_text(text)):
                ids.append(f"{pdf.stem}-p{page_number}-c{index}")
                docs.append(chunk)
                metas.append({"source": pdf.name, "page": page_number})

        print(f"  {len(docs)} chunk dibuat, membuat embedding...")
        embeddings = model.encode(docs, normalize_embeddings=True, show_progress_bar=True).tolist()

        for i in range(0, len(docs), BATCH_SIZE):
            collection.add(
                ids=ids[i:i + BATCH_SIZE],
                documents=docs[i:i + BATCH_SIZE],
                embeddings=embeddings[i:i + BATCH_SIZE],
                metadatas=metas[i:i + BATCH_SIZE],
            )

    print(f"Selesai. Total chunk tersimpan: {collection.count()}")


if __name__ == "__main__":
    main()