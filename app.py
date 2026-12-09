from flask import Flask, jsonify, render_template, request

from src.chain import answer
from src.retriever import list_sources

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/sources")
def sources():
    return jsonify({"sources": list_sources()})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    source = data.get("source") or None

    if not question:
        return jsonify({"error": "Pertanyaan tidak boleh kosong."}), 400
    if len(question) > 500:
        return jsonify({"error": "Pertanyaan terlalu panjang (maksimal 500 karakter)."}), 400

    try:
        result = answer(question, source=source)
    except Exception:
        app.logger.exception("Gagal memproses pertanyaan")
        return jsonify({"error": "Terjadi kesalahan saat memproses pertanyaan."}), 500

    return jsonify({
        "answer": result["answer"],
        "sources": [{"source": s, "page": p} for s, p in result["sources"]],
    })


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)