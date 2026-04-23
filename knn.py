import math

def distance(a, b):
    return math.sqrt(
        (a['area'] - b['area'])**2 +
        (a['rooms'] - b['rooms'])**2 +
        (a['floors'] - b['floors'])**2
    )

def predict_knn(train_data, new_house, k=3):
    distances = []

    for house in train_data:
        d = distance(house, new_house)
        distances.append((d, house['price']))

    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:k]

    return sum(p for _, p in k_nearest) / k