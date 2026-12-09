import os

from dotenv import load_dotenv
from google import genai

from src.retriever import search

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

PROMPT_TEMPLATE = """Kamu adalah asisten informasi seleksi CPNS Tahun 2026.
Jawab pertanyaan HANYA berdasarkan konteks di bawah.
Jika konteks berasal dari beberapa dokumen berbeda, jelaskan jawaban untuk masing-masing dokumen dan sebutkan nama dokumennya.
Jika jawaban tidak ada di konteks, katakan bahwa informasi tidak ditemukan di dokumen yang tersedia. Jangan menebak.
Jawab dalam bahasa Indonesia yang singkat dan jelas.

KONTEKS:
{context}

PERTANYAAN: {question}

JAWABAN:"""


def answer(question, k=6, source=None):
    hits = search(question, k=k, source=source)
    context = "\n\n".join(
        f"[{h['source']} hal. {h['page']}]\n{h['text']}" for h in hits
    )
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    response = client.models.generate_content(model=MODEL, contents=prompt)
    sources = sorted({(h["source"], h["page"]) for h in hits})
    return {"answer": response.text, "sources": sources}


if __name__ == "__main__":
    question = input("Pertanyaan: ")
    result = answer(question)
    print("\n" + result["answer"])
    print("\nSumber yang dibaca:")
    for source, page in result["sources"]:
        print(f"- {source} hal. {page}")