import os
from flask import Flask, request, jsonify
import spacy
from sentence_transformers import SentenceTransformer


app = Flask(__name__)

# --- Lazy globals ---
nlp = None
semantic_model = None


def get_nlp():
    global nlp
    if nlp is None:
        nlp = spacy.load("en_core_web_sm")
    return nlp


def get_semantic_model():
    global semantic_model
    if semantic_model is None:
        semantic_model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
    return semantic_model


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok"}), 200


@app.route('/entities', methods=['POST'])
def entities():
    if not request.is_json:
        return jsonify({"error": "Expected application/json body"}), 400
    data = request.get_json(silent=True) or {}
    text = data.get('text')
    if not text or not isinstance(text, str):
        return jsonify({"error": "Field 'text' is required and must be a string"}), 400

    doc = get_nlp()(text)
    entities = sorted({ent.text.lower() for ent in doc.ents})
    return jsonify({"entities": entities})


@app.route('/embeddings', methods=['POST'])
def embeddings():
    if not request.is_json:
        return jsonify({"error": "Expected application/json body"}), 400
    data = request.get_json(silent=True) or {}
    text = data.get('text')
    if not text or not isinstance(text, str):
        return jsonify({"error": "Field 'text' is required and must be a string"}), 400

    vector = get_semantic_model().encode(text)
    return jsonify({"embedding": vector.tolist()})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5001")), debug=True)


