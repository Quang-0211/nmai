import csv
import random

def get_price(area, rooms, floors, district):
    base = area * 0.03 + rooms * 0.5 + floors * 0.3

    if district == "A":
        base *= 2.0
    elif district == "B":
        base *= 1.4
    else:
        base *= 1.0

    noise = random.uniform(-0.3, 0.3)
    return round(base + noise, 2)

def get_label(price):
    if price < 2:
        return "cheap"
    elif price < 4:
        return "medium"
    else:
        return "expensive"

data = [["area","rooms","floors","district","price","label"]]

for _ in range(200):
    area = random.randint(25, 100)
    rooms = random.randint(1, 6)
    floors = random.randint(1, 5)
    district = random.choice(["A","B","C"])

    price = get_price(area, rooms, floors, district)
    label = get_label(price)

    data.append([area, rooms, floors, district, price, label])

with open("data.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(data)

print("Generated data.csv with 200 rows")