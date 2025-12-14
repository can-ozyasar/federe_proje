import torch
import io
import os
import argparse
import csv
import matplotlib.pyplot as plt
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import StreamingResponse
import uvicorn
from typing import List, Dict
import copy
from common import get_model, model_to_bytes, bytes_to_state_dict

# ==========================================
# 0. AYARLAR VE ARGÜMANLAR
# ==========================================
parser = argparse.ArgumentParser()
parser.add_argument("--min-clients", type=int, default=2, help="Beklenecek istemci sayısı")
parser.add_argument("--experiment-name", type=str, default="Default_Test", help="Rapor klasörünün adı")
parser.add_argument("--port", type=int, default=8000)

args, unknown = parser.parse_known_args()

# Kayıt Klasörünü Ayarla
SAVE_DIR = f"test_results/{args.experiment_name}"
os.makedirs(SAVE_DIR, exist_ok=True)

# CSV Dosyasını Hazırla
CSV_PATH = os.path.join(SAVE_DIR, "metrics.csv")
if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Round", "Loss", "Accuracy", "Timestamp"])

print(f"\n[SİSTEM] 📊 Raporlama Modu Aktif")
print(f"[SİSTEM] 📂 Kayıt Yeri: {SAVE_DIR}")
print(f"[SİSTEM] 👥 Beklenen Hastane Sayısı: {args.min_clients}\n")

app = FastAPI(title="FL Server")

# ==========================================
# 1. GLOBAL DEĞİŞKENLER
# ==========================================
global_model = get_model()
client_updates: List[Dict] = [] 
MIN_CLIENTS_TO_AGGREGATE = args.min_clients
current_round = 0

metrics_history = {"round": [], "loss": [], "accuracy": []}

# ==========================================
# 2. GRAFİK ÇİZİCİ FONKSİYON
# ==========================================
def save_plots():
    """Her round sonunda grafikleri günceller ve kaydeder"""
    plt.figure(figsize=(10, 5))
    
    # Loss Grafiği
    plt.subplot(1, 2, 1)
    plt.plot(metrics_history["round"], metrics_history["loss"], 'r-o')
    plt.title(f"Eğitim Kaybı (Loss) - {args.experiment_name}")
    plt.xlabel("Round")
    plt.ylabel("Loss")
    plt.grid(True)
    
    # Accuracy Grafiği
    plt.subplot(1, 2, 2)
    plt.plot(metrics_history["round"], metrics_history["accuracy"], 'g-o')
    plt.title(f"Doğruluk (Accuracy) - {args.experiment_name}")
    plt.xlabel("Round")
    plt.ylabel("Accuracy (%)")
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "training_graph.png"))
    plt.close()

# ==========================================
# 3. FEDAVG ALGORİTMASI
# ==========================================
def aggregate_models():
    global global_model, client_updates, current_round
    
    print(f"\n[SERVER] Aggregation başlıyor... ({len(client_updates)} istemci)")
    
    # FedAvg Hesaplama
    avg_state_dict = copy.deepcopy(client_updates[0]['state_dict'])
    for key in avg_state_dict.keys():
        for i in range(1, len(client_updates)):
            avg_state_dict[key] += client_updates[i]['state_dict'][key]
        avg_state_dict[key] = torch.div(avg_state_dict[key], len(client_updates))
    
    global_model.load_state_dict(avg_state_dict)
    
    # Metrikleri Hesapla
    avg_loss = sum(c['loss'] for c in client_updates) / len(client_updates)
    avg_acc = sum(c['acc'] for c in client_updates) / len(client_updates)
    
    current_round += 1
    
    # Hafızaya Kaydet
    metrics_history["round"].append(current_round)
    metrics_history["loss"].append(avg_loss)
    metrics_history["accuracy"].append(avg_acc)
    
    print(f"[SERVER] Round {current_round} bitti. Loss: {avg_loss:.4f}, Acc: {avg_acc:.2f}%")
    
    # CSV'ye Kaydet
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([current_round, avg_loss, avg_acc, datetime.now().strftime("%H:%M:%S")])
    
    # Grafiği Güncelle
    save_plots()

    # Modeli Kaydet
    torch.save(global_model.state_dict(), os.path.join(SAVE_DIR, f"global_model_round_{current_round}.pth"))
    
    client_updates = []

# ==========================================
# 4. ENDPOINTS
# ==========================================
@app.get("/")
def read_root():
    return {"status": "Running", "round": current_round}

@app.get("/get_model")
def download_model():
    model_bytes = model_to_bytes(global_model)
    return StreamingResponse(io.BytesIO(model_bytes), media_type="application/octet-stream")

@app.post("/send_update")
async def receive_update(
    file: UploadFile = File(...), 
    loss: float = 0.0, 
    acc: float = 0.0, 
    background_tasks: BackgroundTasks = None
):
    try:
        content = await file.read()
        state_dict = bytes_to_state_dict(content)
        client_updates.append({"state_dict": state_dict, "loss": loss, "acc": acc})
        
        print(f"[SERVER] Veri alındı. Bekleyen: {len(client_updates)}/{MIN_CLIENTS_TO_AGGREGATE}")
        
        if len(client_updates) >= MIN_CLIENTS_TO_AGGREGATE:
            background_tasks.add_task(aggregate_models)
            return {"status": "Aggregating"}
            
        return {"status": "Received", "waiting_for": MIN_CLIENTS_TO_AGGREGATE - len(client_updates)}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=args.port)