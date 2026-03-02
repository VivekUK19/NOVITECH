import tensorflow as tf
from tensorflow import keras
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("big_mart_data.csv")

# Fill missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Convert categorical columns
df = pd.get_dummies(df, drop_first=True)

X = df.drop("Item_Outlet_Sales", axis=1)
y = df["Item_Outlet_Sales"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = keras.Sequential([
    keras.layers.Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(1)
])

model.compile(optimizer='adam',
              loss='mse',
              metrics=['mae'])

model.fit(X_train, y_train, epochs=100, batch_size=32)
model.evaluate(X_test, y_test)