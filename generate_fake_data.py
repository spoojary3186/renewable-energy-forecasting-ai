# Generate a synthetic dataset that "looks like" solar plant data
import numpy as np
import pandas as pd

np.random.seed(42)

hours = 24 * 120  # ~120 days hourly data
start = pd.Timestamp("2024-01-01 00:00:00")
time_index = pd.date_range(start, periods=hours, freq="H")

# Base weather patterns
hour_of_day = time_index.hour.values
month = time_index.month.values

# Temperature: seasonal + daily cycle + noise
temp = 15 + 10*np.sin(2*np.pi*(month-1)/12) + 6*np.sin(2*np.pi*(hour_of_day)/24) + np.random.normal(0, 1.5, hours)

# Solar radiation: zero at night, bell-shaped at day, seasonal amplitude
daylight = np.maximum(0, np.sin(2*np.pi*(hour_of_day-6)/24))  # peak ~noon
season_amp = 0.6 + 0.4*np.sin(2*np.pi*(month-1)/12)
solar = 800 * daylight * season_amp + np.random.normal(0, 30, hours)
solar = np.clip(solar, 0, None)

# Wind speed: mild daily + noise
wind = 3 + 1.2*np.sin(2*np.pi*(hour_of_day)/24 + 1.0) + np.random.normal(0, 0.8, hours)
wind = np.clip(wind, 0, None)

# Humidity: inverse-ish to temp with noise
humidity = 60 - 0.3*temp + np.random.normal(0, 5, hours)
humidity = np.clip(humidity, 10, 100)

# Power generated: depends mostly on solar, a bit on temp & wind; add noise
power = 0.9*solar + 1.5*wind + 0.8*np.maximum(0, temp-10) + np.random.normal(0, 25, hours)
power = np.clip(power, 0, None)

df = pd.DataFrame({
    "datetime": time_index,
    "temperature": temp.round(2),
    "solar_radiation": solar.round(2),
    "wind_speed": wind.round(2),
    "humidity": humidity.round(2),
    "power_generated": power.round(2),
})

df.to_csv("sample_renewable_data.csv", index=False)
print("Wrote sample_renewable_data.csv")
