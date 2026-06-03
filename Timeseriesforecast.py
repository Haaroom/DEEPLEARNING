import openmeteo_requests
import requests_cache
import pandas as pd
import numpy as np
from retry_requests import retry
from keras.models import Sequential
from keras.layers import Dense, LSTM, Input, Dropout
from sklearn.preprocessing import MinMaxScaler

# 1. Set up the Open-Meteo client with cache + retry
cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 9.9252,
    "longitude": 78.1198,
    "start_date": "2024-01-01",
    "end_date": "2025-12-31",
    "hourly": ["temperature_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m"],
}

response = openmeteo.weather_api(url, params=params)[0]
hourly = response.Hourly()

df = pd.DataFrame({
    "date": pd.date_range(
        start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
        end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left"
    ),
    "temp": hourly.Variables(0).ValuesAsNumpy(),
    "humidity": hourly.Variables(1).ValuesAsNumpy(),
    "pressure": hourly.Variables(2).ValuesAsNumpy(),
    "wind": hourly.Variables(3).ValuesAsNumpy(),
})

# 2. Normalize features
feature_cols = ["temp", "humidity", "pressure", "wind"]
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[feature_cols])

# 3. Vectorized Sequence Data Matrix Preparation
lookback = 72
forecast = 24
X_list, y_list = [], []

# Ensure index bounds handle the full lookahead window safely
for i in range(lookback, len(scaled_data) - forecast + 1):
    X_list.append(scaled_data[i - lookback:i])
    # Extract a vector of the NEXT 24 elements of the target column (index 0: temp)
    y_list.append(scaled_data[i:i + forecast, 0])

# Cast explicitly to high-performance NumPy arrays
X = np.array(X_list)
y = np.array(y_list)

# Train/Test Split Execution
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 4. Deep Recurrent Architecture Formulation
model = Sequential([
    Input(shape=(lookback, len(feature_cols))), # Shape: (72, 4)
    # return_sequences=False drops the time dimension, passing only the final hidden state
    LSTM(128, return_sequences=False),          # Output Shape: (Batch, 128)
    Dropout(0.2),
    Dense(64, activation="relu"),               # Output Shape: (Batch, 64)
    Dropout(0.2),
    Dense(forecast)                             # Output Shape: (Batch, 24) -> Matches target y
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()

# 5. Model Execution
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# 6. Evaluation Matrix Check
test_loss, test_mae = model.evaluate(X_test, y_test)
print(f"\n[Evaluation Complete] Test Loss (MSE): {test_loss:.5f} | Test MAE: {test_mae:.5f}")