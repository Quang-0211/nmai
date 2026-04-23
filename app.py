from flask import Flask, render_template, request
from utils import load_data
from knn import predict_knn
from bayes import train_bayes, predict_bayes
from id3 import build_tree, predict_tree
from rules import predict_rule

app = Flask(__name__)

data = load_data("data.csv")

features = ['district', 'area_cat', 'rooms_cat']

bayes_model = train_bayes(data)
tree = build_tree(data, features)

def format_price(price):
    vnd = int(price * 1_000_000_000)
    return f"{price} tỷ (~{vnd:,} VNĐ)"

def get_best_model(result):
    votes = [result["bayes"], result["id3"], result["rule"]]
    return max(set(votes), key=votes.count)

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
                return render_template("index.html", result={"error": "Dữ liệu không hợp lệ"})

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

if __name__ == "__main__":
    app.run(debug=True)