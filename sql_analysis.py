"""
sql_analysis.py
----------------
Loads the order-level dataset into SQLite and runs a set of business-relevant
SQL queries a food-delivery data science team would actually ask:
  1. Average delivery time by city
  2. Impact of traffic density on delivery time (with % slowdown vs Low traffic)
  3. Impact of weather conditions
  4. Delivery-partner performance tiers (rating buckets) and their avg delivery time
  5. Peak-hour order volume analysis (window function: rank hours by order count per city)
  6. Festival-day delay quantification
  7. Rolling 7-day average delivery time trend (window function)
"""

import sqlite3
import pandas as pd

conn = sqlite3.connect("delivery.db")
df = pd.read_csv("orders.csv")
df.to_sql("orders", conn, if_exists="replace", index=False)

def run(title, query):
    print(f"\n{'='*70}\n{title}\n{'='*70}")
    result = pd.read_sql_query(query, conn)
    print(result.to_string(index=False))
    return result

# 1. Avg delivery time by city
run("1. Average delivery time by city", """
SELECT City,
       COUNT(*) AS total_orders,
       ROUND(AVG(Time_taken_min), 2) AS avg_delivery_min
FROM orders
GROUP BY City
ORDER BY avg_delivery_min DESC;
""")

# 2. Traffic density impact, with % slowdown vs Low traffic baseline
run("2. Delivery time by traffic density (% slowdown vs Low)", """
WITH traffic_avg AS (
    SELECT Road_traffic_density,
           AVG(Time_taken_min) AS avg_time
    FROM orders
    GROUP BY Road_traffic_density
),
baseline AS (
    SELECT avg_time FROM traffic_avg WHERE Road_traffic_density = 'Low'
)
SELECT t.Road_traffic_density,
       ROUND(t.avg_time, 2) AS avg_delivery_min,
       ROUND(100.0 * (t.avg_time - b.avg_time) / b.avg_time, 1) AS pct_slower_than_low_traffic
FROM traffic_avg t, baseline b
ORDER BY avg_delivery_min;
""")

# 3. Weather impact
run("3. Delivery time by weather condition", """
SELECT Weather_conditions,
       COUNT(*) AS orders,
       ROUND(AVG(Time_taken_min), 2) AS avg_delivery_min
FROM orders
GROUP BY Weather_conditions
ORDER BY avg_delivery_min DESC;
""")

# 4. Delivery partner rating tiers vs performance
run("4. Delivery-partner rating tier vs avg delivery time", """
SELECT CASE
         WHEN Delivery_person_Ratings >= 4.7 THEN 'Top (4.7-5.0)'
         WHEN Delivery_person_Ratings >= 4.3 THEN 'Good (4.3-4.7)'
         WHEN Delivery_person_Ratings >= 3.8 THEN 'Average (3.8-4.3)'
         ELSE 'Below Average (<3.8)'
       END AS rating_tier,
       COUNT(*) AS orders,
       ROUND(AVG(Time_taken_min), 2) AS avg_delivery_min
FROM orders
GROUP BY rating_tier
ORDER BY avg_delivery_min;
""")

# 5. Peak ordering hours per city (window function: RANK)
run("5. Top-3 peak order hours per city (window function)", """
WITH hourly_counts AS (
    SELECT City, Order_Hour, COUNT(*) AS orders,
           RANK() OVER (PARTITION BY City ORDER BY COUNT(*) DESC) AS hour_rank
    FROM orders
    GROUP BY City, Order_Hour
)
SELECT City, Order_Hour, orders
FROM hourly_counts
WHERE hour_rank <= 3
ORDER BY City, hour_rank;
""")

# 6. Festival delay quantification
run("6. Festival vs non-festival delivery delay", """
SELECT Festival,
       COUNT(*) AS orders,
       ROUND(AVG(Time_taken_min), 2) AS avg_delivery_min
FROM orders
GROUP BY Festival;
""")

# 7. Rolling 7-day avg delivery time (window function)
run("7. Daily avg delivery time with 7-day rolling average (trend)", """
WITH daily AS (
    SELECT Order_Date, ROUND(AVG(Time_taken_min), 2) AS daily_avg
    FROM orders
    GROUP BY Order_Date
)
SELECT Order_Date, daily_avg,
       ROUND(AVG(daily_avg) OVER (
           ORDER BY Order_Date
           ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
       ), 2) AS rolling_7day_avg
FROM daily
ORDER BY Order_Date
LIMIT 15;
""")

conn.close()
print("\n\nAll SQL analyses complete. Database saved as delivery.db")
