import csv

def categorize_area(area):
    if area < 40:
        return "small"
    elif area < 70:
        return "medium"
    else:
        return "large"

def categorize_rooms(rooms):
    if rooms <= 2:
        return "few"
    elif rooms <= 4:
        return "medium"
    else:
        return "many"

def load_data(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            row['area'] = float(row['area'])
            row['rooms'] = int(row['rooms'])
            row['floors'] = int(row['floors'])
            row['price'] = float(row['price'])

            # 🔥 QUAN TRỌNG cho ID3
            row['area_cat'] = categorize_area(row['area'])
            row['rooms_cat'] = categorize_rooms(row['rooms'])

            data.append(row)
    return data