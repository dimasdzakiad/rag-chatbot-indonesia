from flask import Flask, jsonify, request

app = Flask(__name__)

@app.route("/")
def home():
    return jsonify({"status": "ok", "message": "Chatbot API berjalan"})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    pertanyaan = data.get("question", "")
    return jsonify({"answer": f"Kamu bertanya: {pertanyaan}"})

if __name__ == "__main__":
    app.run(debug=True)