import math
from collections import Counter

def entropy(data):
    labels = [row['label'] for row in data]
    counts = Counter(labels)
    total = len(data)

    return -sum((c/total)*math.log2(c/total) for c in counts.values() if c > 0)

def split(data, feature):
    result = {}
    for row in data:
        key = row[feature]
        result.setdefault(key, []).append(row)
    return result

def best_feature(data, features):
    base_entropy = entropy(data)
    best_gain = -1
    best_f = None

    for f in features:
        subsets = split(data, f)
        new_entropy = 0

        for subset in subsets.values():
            new_entropy += len(subset)/len(data) * entropy(subset)

        gain = base_entropy - new_entropy

        if gain > best_gain:
            best_gain = gain
            best_f = f

    return best_f

def build_tree(data, features):
    labels = [row['label'] for row in data]

    if len(set(labels)) == 1:
        return labels[0]

    if not features:
        return Counter(labels).most_common(1)[0][0]

    best = best_feature(data, features)

    if best is None:
        return Counter(labels).most_common(1)[0][0]

    tree = {best: {}}

    subsets = split(data, best)
    for val, subset in subsets.items():
        tree[best][val] = build_tree(
            subset,
            [f for f in features if f != best]
        )

    return tree

def predict_tree(tree, sample):
    if isinstance(tree, str):
        return tree

    feature = list(tree.keys())[0]
    value = sample.get(feature)

    if value in tree[feature]:
        return predict_tree(tree[feature][value], sample)
    else:
        return "unknown"