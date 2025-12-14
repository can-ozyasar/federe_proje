import torch
import io
import os
import argparse  # <--- EKLENDİ
import sys
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import StreamingResponse
import uvicorn
from typing import List, Dict
import copy
from common import get_model, model_to_bytes, bytes_to_state_dict

# ==========================================
# 0. ARGÜMAN PARSE EDİCİ (YENİ)
# ==========================================
# Sunucu başlatılırken parametre alabilmesi için
parser = argparse.ArgumentParser()
parser.add_argument("--min-clients", type=int, default=2, help="Agregasyon için beklenecek en az istemci sayısı")
parser.add_argument("--port", type=int, default=8000, help="Sunucu port numarası")

# Not: FastAPI/Uvicorn ile çakışmaması için sadece bilinen argümanları alıyoruz
args, unknown = parser.parse_known_args()

# ==========================================
# 1. KAYIT SİSTEMİ AYARLARI
# ==========================================
START_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")
SAVE_DIR = f"saved_models/experiment_{START_TIME}"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"[SİSTEM] 📂 Kayıt klasörü: {SAVE_DIR}")
print(f"[SİSTEM] 👥 Hedef İstemci Sayısı: {args.min_clients}")

app = FastAPI(title="FL Server", description="Skin Cancer Federated Learning Hub")

# ==========================================
# 2. GLOBAL DEĞİŞKENLER
# ==========================================
global_model = get_model()
client_updates: List[Dict] = [] 
MIN_CLIENTS_TO_AGGREGATE = args.min_clients  # <--- ARTIK DİNAMİK
current_round = 0

metrics_history = {
    "round": [],
    "loss": [],
    "accuracy": []
}

# ==========================================
# 3. FEDAVG ALGORİTMASI
# ==========================================
def aggregate_models():
    global global_model, client_updates, current_round
    
    print(f"\n[SERVER] Aggregation başlıyor... ({len(client_updates)} istemci)")
    
    avg_state_dict = copy.deepcopy(client_updates[0]['state_dict'])
    
    for key in avg_state_dict.keys():
        for i in range(1, len(client_updates)):
            avg_state_dict[key] += client_updates[i]['state_dict'][key]
        avg_state_dict[key] = torch.div(avg_state_dict[key], len(client_updates))
    
    global_model.load_state_dict(avg_state_dict)
    
    avg_loss = sum(c['loss'] for c in client_updates) / len(client_updates)
    avg_acc = sum(c['acc'] for c in client_updates) / len(client_updates)
    
    current_round += 1
    metrics_history["round"].append(current_round)
    metrics_history["loss"].append(avg_loss)
    metrics_history["accuracy"].append(avg_acc)
    
    print(f"[SERVER] Round {current_round} tamamlandı. Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}")
    
    try:
        save_filename = f"global_model_round_{current_round}.pth"
        save_path = os.path.join(SAVE_DIR, save_filename)
        torch.save(global_model.state_dict(), save_path)
        print(f"[SİSTEM] ✅ Model kaydedildi: {save_path}")
    except Exception as e:
        print(f"[HATA] Kayıt hatası: {e}")

    client_updates = []

# ==========================================
# 4. ENDPOINTS
# ==========================================
@app.get("/")
def read_root():
    return {"status": "Running", "round": current_round, "min_clients": MIN_CLIENTS_TO_AGGREGATE}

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
        
        client_updates.append({
            "state_dict": state_dict,
            "loss": loss,
            "acc": acc
        })
        
        print(f"[SERVER] Güncelleme alındı. Bekleyen: {len(client_updates)}/{MIN_CLIENTS_TO_AGGREGATE}")
        
        if len(client_updates) >= MIN_CLIENTS_TO_AGGREGATE:
            background_tasks.add_task(aggregate_models)
            return {"status": "Aggregating"}
            
        return {"status": "Received", "waiting_for": MIN_CLIENTS_TO_AGGREGATE - len(client_updates)}
        
    except Exception as e:
        return {"error": str(e)}

@app.get("/metrics")
def get_metrics():
    if not metrics_history["round"]:
        return {"round": 0, "loss": 0.0, "accuracy": 0.0, "history": metrics_history}
    
    return {
        "round": metrics_history["round"][-1],
        "loss": metrics_history["loss"][-1],
        "accuracy": metrics_history["accuracy"][-1],
        "history": metrics_history
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=args.port)