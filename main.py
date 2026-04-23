from utils import load_data
from knn import predict_knn
from bayes import train_bayes, predict_bayes
from id3 import build_tree, predict_tree
from rules import predict_rule

data = load_data("data.csv")

# train
bayes_model = train_bayes(data)
tree = build_tree(data, ['district'])

# input test
new_house = {
    'area': 65,
    'rooms': 3,
    'floors': 2,
    'district': 'B'
}

print("=== Prediction ===")
print("KNN price:", predict_knn(data, new_house))
print("Bayes label:", predict_bayes(bayes_model, new_house))
print("ID3 label:", predict_tree(tree, new_house))
print("Rule label:", predict_rule(new_house))