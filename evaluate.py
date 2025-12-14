# MODEL DOĞRULUĞU İÇİN TEST ETME 

import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import os

# ==========================================
# AYARLAR (BURAYI KENDİNE GÖRE DÜZENLE)
# ==========================================
# 1. Test verisinin olduğu klasör
TEST_DATA_PATH = "/home/canoz/Desktop/federe_proje/archive./data/test" 

# 2. Test etmek istediğin model dosyasının yolu (Kendi dosya yolunu buraya yapıştır)
# Örnek: "saved_models/experiment_20251209_225326/global_model_round_4.pth"
MODEL_PATH = "/home/canoz/Desktop/federe_proje/saved_models/experiment_20251209_225326/global_model_round_5.pth"
# 3. Batch boyutu (Test için fark etmez, 32 iyidir)
BATCH_SIZE = 32

# ==========================================
# MODEL MİMARİSİ (Aynı Olmak Zorunda)
# ==========================================
def get_model(num_classes=2):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

def evaluate():
    # Cihaz seçimi
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TEST] Cihaz: {device}")
    
    # 1. Veri Hazırlığı (Augmentation YOK, sadece sadeleştirme)
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Klasörden veriyi yükle
    try:
        test_dataset = datasets.ImageFolder(root=TEST_DATA_PATH, transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
        classes = test_dataset.classes # ['benign', 'malignant']
        print(f"[TEST] Toplam {len(test_dataset)} test resmi bulundu.")
        print(f"[TEST] Sınıflar: {classes}")
    except Exception as e:
        print(f"[HATA] Test klasörü bulunamadı veya yapı hatalı: {e}")
        return

    # 2. Modeli Yükle
    print(f"[TEST] Model yükleniyor: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print("[HATA] Model dosyası bulunamadı! Yolu kontrol et.")
        return

    model = get_model()
    # Modeli CPU'ya uygun şekilde yükle
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    
    # 3. Değerlendirme Modu (Çok Önemli!)
    model.eval() 
    
    all_preds = []
    all_labels = []
    
    print("[TEST] Tahminler yapılıyor...")
    
    with torch.no_grad(): # Hafıza tasarrufu (Eğitim yapmıyoruz)
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 4. Raporlama
    print("\n" + "="*50)
    print(" 📊 TEST SONUÇ RAPORU")
    print("="*50)
    
    # Doğruluk
    acc = accuracy_score(all_labels, all_preds)
    print(f"✅ Genel Doğruluk (Accuracy): %{acc*100:.2f}")
    
    # Detaylı Rapor
    print("\n📋 Sınıf Bazlı Detaylar:")
    print(classification_report(all_labels, all_preds, target_names=classes))
    
    # 5. Confusion Matrix (Görsel)
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Tahmin Edilen (Predicted)')
    plt.ylabel('Gerçek Durum (True)')
    plt.title('Confusion Matrix (Hata Matrisi)')
    plt.savefig('confusion_matrix.png')
    print("\n[BİLGİ] 📊 Hata matrisi 'confusion_matrix.png' olarak kaydedildi.")

if __name__ == "__main__":
    evaluate()