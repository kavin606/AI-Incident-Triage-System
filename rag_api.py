from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

app = Flask(__name__)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load vector database
index = faiss.read_index("kb_faiss_index.bin")
kb = pickle.load(open("kb_dataframe.pkl","rb"))

@app.route("/resolve", methods=["POST"])
def resolve():

    try:

        data = request.get_json()

        if not data:
            return jsonify({"error": "No JSON received"}), 400

        incident_text = data.get("description")

        if not incident_text:
            return jsonify({"error": "description missing"}), 400

        query_vec = model.encode([incident_text])

        D, I = index.search(np.array(query_vec), k=1)

        results = []

        for idx in I[0]:
            results.append({
                "problem": kb.iloc[idx]["problem"],
                "resolution": kb.iloc[idx]["resolution"]
            })

        return jsonify({
            "query": incident_text,
            "suggestions": results
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(port=8000)