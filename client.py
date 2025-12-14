import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
import requests
import random
import io
import copy
import time
import argparse
import numpy as np
from common import get_model, SkinCancerDataset, model_to_bytes, bytes_to_state_dict

# ==========================================
# AYARLAR
# ==========================================
SERVER_URL = "http://localhost:8000"
EPOCHS = 5
BATCH_SIZE = 16
LR = 0.001
MU = 0.01
WEIGHT_DECAY = 1e-4

# Cihaz ayarı
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=str, default=SERVER_URL)
    parser.add_argument("--real-data", action="store_true")
    parser.add_argument("--data-path", type=str, default=None)
    # --- YENİ EKLENEN ARGÜMANLAR ---
    parser.add_argument("--rank", type=int, default=0, help="Bu istemcinin sıra numarası (0, 1, 2...)")
    parser.add_argument("--total-clients", type=int, default=2, help="Toplam kaç istemci çalışacak?")
    return parser.parse_args()

# ==========================================
# FEDPROX LOSS
# ==========================================
def fedprox_loss(local_model, global_model, mu):
    proximal_term = 0.0
    for local_param, global_param in zip(local_model.parameters(), global_model.parameters()):
        proximal_term += (mu / 2) * torch.norm((local_param - global_param)) ** 2
    return proximal_term

# ==========================================
# DENGELİ SAMPLER (SUBSET UYUMLU)
# ==========================================
def make_balanced_sampler_for_subset(dataset, indices):
    """
    Sadece kendine ayrılan veri dilimi (indices) içindeki sınıfları sayar
    ve ona göre ağırlık hesaplar.
    """
    # Alt kümedeki etiketleri çek
    subset_labels = [dataset.labels[i] for i in indices]
    
    # Sınıf sayılarını bul
    class_counts = np.bincount(subset_labels)
    # Eğer bir sınıf hiç yoksa hata vermemesi için kontrol
    if len(class_counts) < 2:
        print("[UYARI] Bu istemcideki veri diliminde sadece tek bir sınıf var!")
        return None

    print(f"[VERİ DİLİMİ] Benign: {class_counts[0]}, Malignant: {class_counts[1]}")
    
    # Ağırlıkları hesapla
    class_weights = 1. / class_counts
    sample_weights = [class_weights[label] for label in subset_labels]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler

# ==========================================
# EĞİTİM DÖNGÜSÜ
# ==========================================
def train(local_model, global_model_state, train_loader):
    local_model.to(device)
    local_model.train()
    
    global_model = copy.deepcopy(local_model)
    global_model.load_state_dict(global_model_state)
    global_model.eval()
    for param in global_model.parameters():
        param.requires_grad = False
        
    optimizer = optim.SGD(local_model.parameters(), lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    criterion = nn.CrossEntropyLoss()
    
    epoch_loss_sum = 0.0
    correct = 0
    total = 0
    
    for epoch in range(EPOCHS):
        batch_loss_sum = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = local_model(inputs)
            
            ce_loss = criterion(outputs, labels)
            prox_loss = fedprox_loss(local_model, global_model, MU)
            loss = ce_loss + prox_loss
            
            loss.backward()
            optimizer.step()
            
            batch_loss_sum += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        scheduler.step()
        avg_batch_loss = batch_loss_sum / len(train_loader)
        epoch_loss_sum += avg_batch_loss
        print(f"    --> Epoch {epoch+1}/{EPOCHS} Loss: {avg_batch_loss:.4f}")
            
    final_avg_loss = epoch_loss_sum / EPOCHS
    final_accuracy = 100 * correct / total
    return local_model, final_avg_loss, final_accuracy

# ==========================================
# ANA İŞ AKIŞI
# ==========================================
def run_client():
    args = get_args()
    
    client_name = f"Hospital_{args.rank + 1}"
    print(f"\n[{client_name}] Başlatılıyor... (Cihaz: {device})")
    
    # 1. Tüm Veri Setini Yükle
    full_dataset = SkinCancerDataset(
        root_dir=args.data_path, 
        simulated=(not args.real_data),
        is_train=True
    )
    
    # ============================================================
    # 2. VERİYİ KARIŞTIR VE BÖL (YENİLENEN KISIM)
    # ============================================================
    total_size = len(full_dataset)
    
    # Tüm indeksleri (0'dan 2000'e kadar sayıları) bir liste yap
    all_indices = list(range(total_size))
    
    # BU LİSTEYİ KARIŞTIR (Sabit seed ile - Önemli!)
    # Sabit seed (42) kullanıyoruz ki Client 1 ve Client 2 aynı karışık listeyi görsün.
    # Yoksa veri çakışması olur.
    random.Random(42).shuffle(all_indices)
    
    # Şimdi paylaştırma yapalım
    split_size = total_size // args.total_clients
    start_idx = args.rank * split_size
    end_idx = (args.rank + 1) * split_size if args.rank != args.total_clients - 1 else total_size
    
    # Karışık listeden payımıza düşeni alıyoruz
    my_indices = all_indices[start_idx : end_idx]
    my_subset = Subset(full_dataset, my_indices)
    
    print(f"[{client_name}] Toplam {total_size} resimden {len(my_indices)} tanesini aldı.")
    # ============================================================

    # 3. Dengeli Sampler Hazırla
    if not args.real_data:
        train_loader = DataLoader(my_subset, batch_size=BATCH_SIZE, shuffle=True)
    else:
        try:
            sampler = make_balanced_sampler_for_subset(full_dataset, my_indices)
            if sampler:
                train_loader = DataLoader(my_subset, batch_size=BATCH_SIZE, sampler=sampler)
                print(f"[{client_name}] Sampler aktif!")
            else:
                train_loader = DataLoader(my_subset, batch_size=BATCH_SIZE, shuffle=True)
        except Exception as e:
            print(f"[UYARI] Sampler hatası: {e}. Normal shuffle kullanılıyor.")
            train_loader = DataLoader(my_subset, batch_size=BATCH_SIZE, shuffle=True)
    
    model = get_model()

    while True:
        try:
            print(f"\n[{client_name}] Global model bekleniyor...")
            response = requests.get(f"{args.server}/get_model")
            
            if response.status_code == 200:
                global_weights = bytes_to_state_dict(response.content)
                model.load_state_dict(global_weights)
                
                print(f"[{client_name}] Eğitim başladı...")
                start_time = time.time()
                
                trained_model, loss, acc = train(model, global_weights, train_loader)
                
                duration = time.time() - start_time
                print(f"[{client_name}] Bitti ({duration:.1f}s). Loss: {loss:.4f}, Acc: {acc:.2f}%")
                
                # Modeli Gönder
                model_bytes = model_to_bytes(trained_model)
                files = {'file': ('model.pth', model_bytes, 'application/octet-stream')}
                data = {
                    'loss': loss, 
                    'acc': acc, 
                    'client_id': client_name  # İsmi sunucuya bildir
                }
                
                res = requests.post(f"{args.server}/send_update", files=files, params=data)
                print(f"[{client_name}] Sunucu yanıtı: {res.json()}")
                
                print(f"[{client_name}] Dinleniyor (5sn)...")
                time.sleep(5)
            else:
                time.sleep(5)

        except Exception as e:
            print(f"[HATA] Sunucu yok. Tekrar deneniyor... ({e})")
            time.sleep(5)

if __name__ == "__main__":
    run_client()