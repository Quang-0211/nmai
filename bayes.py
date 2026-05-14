from collections import defaultdict
features = ['district', 'area_cat', 'rooms_cat']
def train_bayes(data):
    label_count = defaultdict(int)
    feature_count = {}

    for row in data:
        label = row['label']
        label_count[label] += 1
        print(row['area_cat']);
        if label not in feature_count:
            feature_count[label] = defaultdict(lambda: defaultdict(int))

        for key in features:
            feature_count[label][key][row[key]] += 1

    return label_count, feature_count

def predict_bayes(model, new_house):
    label_count, feature_count = model
    total = sum(label_count.values())

    best_label = None
    best_prob = -1

    for label in label_count:
        prob = label_count[label] / total

        for key in features:
            count = feature_count[label][key][new_house[key]] 
            prob *= count / (label_count[label] )

        if prob > best_prob:
            best_prob = prob
            best_label = label

    return best_label