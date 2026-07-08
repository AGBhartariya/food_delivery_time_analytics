"""
generate_data.py
-----------------
Generates a realistic synthetic food-delivery order dataset, modeled on the
structure of public Swiggy/Zomato delivery-operations datasets (order-level
records with delivery partner attributes, weather/traffic conditions, and
delivery time as the target variable).

Note: This is SYNTHETIC data generated with realistic distributions and
relationships (e.g. traffic and weather genuinely slow down delivery times,
higher-rated partners are faster, festivals add delay). It is used here to
demonstrate SQL + analytics + ML workflow end-to-end, not to represent real
Swiggy order records.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N = 8000

cities = ["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune", "Kolkata", "Ahmedabad"]
city_weights = [0.20, 0.18, 0.16, 0.12, 0.10, 0.10, 0.08, 0.06]

weather_conditions = ["Sunny", "Cloudy", "Fog", "Stormy", "Windy", "Sandstorms"]
weather_weights = [0.35, 0.25, 0.10, 0.10, 0.15, 0.05]

traffic_levels = ["Low", "Medium", "High", "Jam"]
traffic_weights = [0.30, 0.35, 0.25, 0.10]

vehicle_types = ["motorcycle", "scooter", "electric_scooter", "bicycle"]
vehicle_weights = [0.55, 0.30, 0.10, 0.05]

order_types = ["Snack", "Meal", "Drinks", "Buffet"]
order_weights = [0.35, 0.40, 0.15, 0.10]

rows = []
start_date = datetime(2025, 1, 1)

for i in range(N):
    order_id = f"ORD{100000+i}"
    city = np.random.choice(cities, p=city_weights)
    weather = np.random.choice(weather_conditions, p=weather_weights)
    traffic = np.random.choice(traffic_levels, p=traffic_weights)
    vehicle = np.random.choice(vehicle_types, p=vehicle_weights)
    order_type = np.random.choice(order_types, p=order_weights)

    delivery_person_age = int(np.clip(np.random.normal(29, 6), 18, 50))
    delivery_person_rating = round(np.clip(np.random.normal(4.4, 0.35), 2.5, 5.0), 1)

    distance_km = round(np.clip(np.random.exponential(4.5), 0.5, 25), 2)
    multiple_deliveries = np.random.choice([0, 1, 2, 3], p=[0.55, 0.30, 0.10, 0.05])
    festival = np.random.choice(["No", "Yes"], p=[0.93, 0.07])
    vehicle_condition = np.random.choice([0, 1, 2], p=[0.15, 0.55, 0.30])  # 0=poor,2=good

    order_date = start_date + timedelta(days=int(np.random.uniform(0, 365)))
    hour = int(np.clip(np.random.normal(19, 4), 8, 23))  # peaks around dinner time

    # ---- Realistic delivery-time model (this is what makes the data useful for analytics) ----
    base_time = 12  # minutes, base prep + travel
    time_taken = base_time
    time_taken += distance_km * 2.1  # distance effect

    traffic_penalty = {"Low": 0, "Medium": 4, "High": 9, "Jam": 16}
    time_taken += traffic_penalty[traffic]

    weather_penalty = {"Sunny": 0, "Cloudy": 1, "Windy": 2, "Fog": 6, "Stormy": 10, "Sandstorms": 8}
    time_taken += weather_penalty[weather]

    time_taken += multiple_deliveries * 5.5
    time_taken -= (delivery_person_rating - 4.0) * 4  # higher rated = faster
    time_taken += (2 - vehicle_condition) * 3  # poor vehicle = slower
    time_taken += 7 if festival == "Yes" else 0
    time_taken += np.random.normal(0, 3.5)  # noise

    time_taken = max(10, round(time_taken, 1))

    rows.append({
        "Order_ID": order_id,
        "Order_Date": order_date.strftime("%Y-%m-%d"),
        "Order_Hour": hour,
        "City": city,
        "Delivery_person_Age": delivery_person_age,
        "Delivery_person_Ratings": delivery_person_rating,
        "Distance_km": distance_km,
        "Weather_conditions": weather,
        "Road_traffic_density": traffic,
        "Vehicle_condition": vehicle_condition,
        "Type_of_order": order_type,
        "Type_of_vehicle": vehicle,
        "multiple_deliveries": multiple_deliveries,
        "Festival": festival,
        "Time_taken_min": time_taken,
    })

df = pd.DataFrame(rows)
df.to_csv("orders.csv", index=False)
print(f"Generated {len(df)} rows -> orders.csv")
print(df.head())
