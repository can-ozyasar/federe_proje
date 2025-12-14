import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import time

st.set_page_config(page_title="FL Dashboard", layout="wide")

st.title("🏥 Cilt Kanseri Federe Öğrenme Paneli")

# Sidebar - Ayarlar
st.sidebar.header("Bağlantı Ayarları")
server_url = st.sidebar.text_input("Sunucu URL", "http://localhost:8000")
refresh_rate = st.sidebar.slider("Yenileme Hızı (sn)", 1, 10, 2)

# Placeholder'lar (Canlı güncelleme için)
metric_col1, metric_col2, metric_col3 = st.columns(3)
chart_placeholder = st.empty()

def fetch_data():
    try:
        response = requests.get(f"{server_url}/metrics")
        if response.status_code == 200:
            return response.json()
    except:
        return None
    return None

# Ana döngü
while True:
    data = fetch_data()
    
    if data:
        # Metrik Kartları
        with metric_col1:
            st.metric("Round Sayısı", data["round"])
        with metric_col2:
            st.metric("Global Loss", f"{data['loss']:.4f}")
        with metric_col3:
            st.metric("Global Accuracy", f"{data['accuracy']:.2f}%")
        
        # Grafikler
        history = data["history"]
        if history["round"]:
            df = pd.DataFrame({
                "Round": history["round"],
                "Loss": history["loss"],
                "Accuracy": history["accuracy"]
            })
            
            # Çift eksenli grafik oluşturma
            fig = go.Figure()
            
            # Loss çizgisi
            fig.add_trace(go.Scatter(
                x=df["Round"], y=df["Loss"],
                name="Loss", mode='lines+markers', line=dict(color='firebrick')))
            
            # Accuracy çizgisi (İkinci Y ekseni)
            fig.add_trace(go.Scatter(
                x=df["Round"], y=df["Accuracy"],
                name="Accuracy", mode='lines+markers', line=dict(color='royalblue'), yaxis='y2'))
            
            fig.update_layout(
                title="Eğitim Performansı",
                xaxis_title="Round",
                yaxis=dict(title="Loss"),
                yaxis2=dict(title="Accuracy", overlaying='y', side='right'),
                legend=dict(x=0, y=1.1, orientation='h')
            )
            
            chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"chart_{time.time()}")
        else:
            chart_placeholder.info("Henüz eğitim verisi yok. İstemcilerin bağlanması bekleniyor...")
            
    else:
        st.error(f"Sunucuya bağlanılamıyor: {server_url}")
    
    time.sleep(refresh_rate)