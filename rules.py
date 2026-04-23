def predict_rule(house):
    if house['area'] > 70 and house['rooms'] >= 3:
        return "expensive"
    elif house['area'] < 40:
        return "cheap"
    else:
        return "medium"