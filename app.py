from flask import Flask, render_template, request, jsonify
from utils import load_data
from knn import predict_knn
from bayes import train_bayes, predict_bayes
from id3 import build_tree, predict_tree
from rules import predict_rule

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from openai import OpenAI  

app = Flask(__name__)

# =========================
# LOAD DATA + ML MODELS
# =========================
data = load_data("data.csv")

features = ['district', 'area_cat', 'rooms_cat']

bayes_model = train_bayes(data)
tree = build_tree(data, features)

# =========================
# RAG SETUP (TF-IDF)
# =========================
with open("data.txt", "r", encoding="utf-8") as f:
    docs = f.readlines()

vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(docs)

def retrieve(query, k=3):
    query_vec = vectorizer.transform([query])
    scores = (doc_vectors @ query_vec.T).toarray().flatten()
    top_idx = np.argsort(scores)[-k:][::-1]
    return [docs[i] for i in top_idx]


# =========================
# OPENAI CLIENT (FIXED)
# =========================
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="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"   # ⚠️ PHẢI là key OpenRouter
)
def call_llm(question, context):
    print(context)
    prompt = f"""
Bạn là trợ lý AI trả lời dựa trên dữ liệu.

Ngữ cảnh:
{context}

Câu hỏi:
{question}

Trả lời ngắn gọn, rõ ràng có thể kèm một số tư vấn thêm về nhà ở cho khách hàng:
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b:free",
        messages=[
            {"role": "user", "content": prompt}
        ]
        
    )
    print(response.choices[0].message.content)
    return response.choices[0].message.content


# =========================
# HELPER FUNCTIONS
# =========================
def format_price(price):
    vnd = int(price * 1_000_000_000)
    return f"{price} tỷ (~{vnd:,} VNĐ)"


def get_best_model(result):
    votes = [result["bayes"], result["id3"], result["rule"]]
    return max(set(votes), key=votes.count)


# =========================
# HOME PAGE (ML)
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    best = None

    if request.method == "POST":
        try:
            house = {
                'area': float(request.form['area']),
                'rooms': int(request.form['rooms']),
                'floors': int(request.form['floors']),
                'district': request.form['district']
            }

            if house['area'] <= 0 or house['rooms'] <= 0:
                return render_template("index.html",
                                       result={"error": "Dữ liệu không hợp lệ"})

            house['area_cat'] = "small" if house['area'] < 40 else "medium" if house['area'] < 70 else "large"
            house['rooms_cat'] = "few" if house['rooms'] <= 2 else "medium" if house['rooms'] <= 4 else "many"

            result = {
                "knn": format_price(round(predict_knn(data, house), 2)),
                "bayes": predict_bayes(bayes_model, house),
                "id3": predict_tree(tree, house),
                "rule": predict_rule(house)
            }

            best = get_best_model(result)

        except Exception as e:
            result = {"error": str(e)}

    return render_template("index.html", result=result, best=best)


# =========================
# RAG CHAT API
# =========================
@app.route("/ask", methods=["POST"])
def ask():
    print("RAG API called")

    data_req = request.get_json()
    question = data_req.get("question") if data_req else None

    if not question:
        return jsonify({"error": "Missing question"}), 400

    # 1. Retrieve context
    docs_found = retrieve(question, k=3)
    context = "\n".join(docs_found)

    # 2. Call LLM
    answer = call_llm(question, context)

    return jsonify({
        "question": question,
        "context": docs_found,
        "answer": answer
    })


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)