import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import pickle
import os
from datetime import datetime, timedelta
from utils.stockbit_api import fetch_realtime_data
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="Prediksi Pergerakan Saham", layout="wide")

# ⏱️ Auto-refresh setiap 60 detik
st_autorefresh(interval=60 * 1000, key="data_refresh")

# Sidebar
st.sidebar.title("Tentang Proyek Ini")
st.sidebar.markdown("""
**Prediksi Arah Harga Saham**
- Berdasarkan data real-time dari LOB (10 level bid/offer)
- Model: LSTM (Utama), dengan pembanding GRU dan BiLSTM

**Akurasi pada pengujian:**
- LSTM: 60%
- GRU: 67%
- BiLSTM: 59%
- Saham: TPIA, CUAN, BREN, PTRO, BRPT
""")

stock_list = ["TPIA", "CUAN", "BREN", "PTRO", "BRPT"]
selected_stock = st.radio("Pilih Saham", options=stock_list, horizontal=True, index=0)

model_path = f"app/model/model_{selected_stock}.keras"
scaler_path = f"app/model/scaler_{selected_stock}.pkl"
csv_predict_path = f"app/data/predict_live_lob_{selected_stock}.csv"

# 🔁 Load model & scaler
if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    st.error(f"Model atau scaler tidak ditemukan untuk {selected_stock}")
    st.stop()

model = load_model(model_path)
with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

# ===============================
# 🔄 Ambil data real-time & update CSV max 5 baris
# ===============================
data = fetch_realtime_data(selected_stock)
if data:
    row = {
        "timestamp": data["timestamp"],
        "last_price": data["last_price"],
        "percentage_change": data["percentage_change"],
        "high_price": data["high_price"],
        "low_price": data["low_price"]
    }
    for i in range(10):
        row[f"bid_price_{i+1}"] = data["bid"][i]["price"] if i < len(data["bid"]) else None
        row[f"bid_volume_{i+1}"] = data["bid"][i]["volume"] if i < len(data["bid"]) else None
        row[f"offer_price_{i+1}"] = data["offer"][i]["price"] if i < len(data["offer"]) else None
        row[f"offer_volume_{i+1}"] = data["offer"][i]["volume"] if i < len(data["offer"]) else None

    new_df = pd.DataFrame([row])
    new_df['timestamp'] = pd.to_datetime(new_df['timestamp'])

    if os.path.exists(csv_predict_path):
        old_df = pd.read_csv(csv_predict_path, parse_dates=['timestamp'])
        combined_df = pd.concat([old_df, new_df], ignore_index=True)
        combined_df = combined_df.sort_values("timestamp").drop_duplicates(subset="timestamp")
        combined_df = combined_df.tail(5)  # Simpan hanya 5 data terakhir
        combined_df.to_csv(csv_predict_path, index=False)
    else:
        new_df.to_csv(csv_predict_path, index=False)

# ===============================
# 💾 Tampilkan Tabel Histori LOB
# ===============================
st.subheader("📋 Tabel Data LOB (5 Data Terakhir)")

if os.path.exists(csv_predict_path):
    df_hist = pd.read_csv(csv_predict_path, parse_dates=["timestamp"])
    df_hist = df_hist.sort_values("timestamp")

    if df_hist.empty:
        st.warning("Belum ada data.")
    else:
        format_harga = lambda x: f"Rp {int(x):,}".replace(",", ".") if pd.notnull(x) else "-"
        format_volume = lambda x: f"{int(x):,}".replace(",", ".") if pd.notnull(x) else "-"

        display_df = df_hist.copy()
        for col in display_df.columns:
            if 'price' in col:
                display_df[col] = display_df[col].apply(format_harga)
            elif 'volume' in col:
                display_df[col] = display_df[col].apply(format_volume)

        with st.expander("🔍 Lihat Tabel LOB"):
            st.dataframe(display_df.style.set_table_styles([
                {'selector': 'thead th', 'props': [('background-color', '#f2f2f2'), ('color', 'black'), ('font-weight', 'bold')]}
            ]), use_container_width=True)
else:
    st.warning("CSV belum tersedia. Silakan tunggu beberapa saat...")

# ===============================
# 🔮 Prediksi
# ===============================
if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None

if st.button("🔁 Start Prediksi"):
    df = pd.read_csv(csv_predict_path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp")

    if len(df) < 5:
        st.warning("Belum cukup data (minimal 5 data terakhir).")
        st.stop()

    df_input = df[-5:].copy()
    features = df_input.drop(columns=["timestamp"])
    scaled = scaler.transform(features)
    X_input = scaled.reshape(1, 5, -1)

    # Prediksi
    pred = model.predict(X_input, verbose=0)
    label = np.argmax(pred)
    confidence = np.max(pred)
    label_map = {0: "Turun 📉", 1: "Tetap ➖", 2: "Naik 📈"}
    pred_label = label_map[label]

    last_before = df_input['last_price'].iloc[-2]
    last_now = df_input['last_price'].iloc[-1]

    # Simpan hasil prediksi di session state
    st.session_state["prediction_result"] = {
        "pred_label": pred_label,
        "confidence": confidence,
        "last_before": last_before,
        "last_now": last_now,
        "chart_df": df_input[['timestamp', 'last_price']]
    }

# ===============================
# 📈 Tampilkan Hasil Prediksi (Selalu jika tersedia)
# ===============================
if st.session_state["prediction_result"] is not None:
    result = st.session_state["prediction_result"]

    col1, col2 = st.columns([3, 1])
    with col1:
        st.title(f"Histori Harga Saham: {selected_stock}")
        chart_df = result["chart_df"].set_index("timestamp")
        chart_df['last_price_rp'] = chart_df['last_price'].apply(lambda x: round(x))
        st.line_chart(chart_df['last_price_rp'])

    with col2:
        st.subheader("📊 Prediksi Harga 2 Menit ke Depan")
        st.markdown(f"""
        <div style='padding: 1rem; background-color: #f0f2f6; border-radius: 0.5rem; text-align: center;'>
            <h2 style='color: #2c7be5;'>Prediksi</h2>
            <h1 style='color: #2b8a3e;'>{result["pred_label"]}</h1>
            <p>Confidence: <strong>{result["confidence"]:.2f}</strong></p>
        </div>
        """, unsafe_allow_html=True)

        last_before_rp = f"Rp {result['last_before']:,.0f}".replace(",", ".")
        last_now_rp = f"Rp {result['last_now']:,.0f}".replace(",", ".")

        st.markdown(f"""
        <div style='margin-top: 1rem; padding: 0.75rem; background-color: #ffffff; border-radius: 0.5rem; text-align: left; border: 1px solid #ccc;'>
            <p><strong>Harga sebelum prediksi:</strong> {last_before_rp}</p>
            <p><strong>Harga saat ini:</strong> {last_now_rp}</p>
        </div>
        """, unsafe_allow_html=True)
