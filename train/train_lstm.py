import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import class_weight
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

# --------------------------
# GANTI INI UNTUK SET SAHAM
# --------------------------
stock = "CUAN"
csv_path = f"app/data/lob_data_{stock}.csv"
model_path = f"app/model/model_{stock}.keras"
scaler_path = f"app/model/scaler_{stock}.pkl"

# --------------------------
# BACA DATA
# --------------------------
df = pd.read_csv(csv_path)

# Label: selisih harga 5 menit ke depan
df['price_diff'] = df['last_price'].shift(-5) - df['last_price']
df['target'] = df['price_diff'].apply(lambda x: -1 if x < 0 else (1 if x > 0 else 0))
df.dropna(inplace=True)

# Fitur = semua kecuali timestamp, diff, target
features = df.drop(columns=['timestamp', 'price_diff', 'target'])
labels = df['target']

# Scaling
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(features)

# Save scaler
os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)

# Window size = 1 (1 snapshot saja)
window_size = 1
X, y = [], []
for i in range(len(scaled_features) - window_size):
    X.append(scaled_features[i:i+window_size])
    y.append(labels.iloc[i+window_size])

X = np.array(X)
y = np.array(y)

# Encode label ke 0, 1, 2
y_encoded = np.where(y == -1, 0, np.where(y == 0, 1, 2))
y_cat = to_categorical(y_encoded, num_classes=3)

# Hitung class weights (karena data imbang tidak dijamin)
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_encoded),
    y=y_encoded
)
class_weights_dict = dict(enumerate(class_weights))

# Split train-val-test
X_train, X_temp, y_train, y_temp = train_test_split(X, y_cat, test_size=0.3, stratify=y_encoded, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=np.argmax(y_temp, axis=1), random_state=42)

# --------------------------
# MODEL LSTM
# --------------------------
model = Sequential()
model.add(LSTM(64, input_shape=(X.shape[1], X.shape[2])))
model.add(Dropout(0.1))
model.add(Dense(32, activation='relu'))
model.add(Dense(3, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Early Stopping
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Training
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    class_weight=class_weights_dict,
    callbacks=[early_stop],
    verbose=1
)

# --------------------------
# Evaluasi
# --------------------------
y_pred = model.predict(X_test)
y_pred_labels = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

label_mapping = {0: -1, 1: 0, 2: 1}
y_pred_labels = [label_mapping[i] for i in y_pred_labels]
y_true = [label_mapping[i] for i in y_true]

print(f"\n📈 Akurasi untuk {stock}: {accuracy_score(y_true, y_pred_labels):.4f}")
print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred_labels, target_names=["Turun (-1)", "Tetap (0)", "Naik (1)"]))

# Simpan model
model.save(model_path)
print(f"\n✅ Model berhasil disimpan di: {model_path}")