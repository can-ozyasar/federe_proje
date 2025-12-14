import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset
from PIL import Image
import os
import io

# ==========================================
# 1. MODEL MİMARİSİ
# ==========================================
def get_model(num_classes=2):
    """
    ResNet18 modelini yükler.
    """
    # Weights parametresi ile en güncel ağırlıkları çağırıyoruz
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    
    # Son katmanı (fc) değiştir
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model

# ==========================================
# 2. VERİ SETİ SINIFI (Gelişmiş Augmentation)
# ==========================================
class SkinCancerDataset(Dataset):
    def __init__(self, root_dir=None, simulated=True, transform=None, is_train=True):
        self.root_dir = root_dir
        self.simulated = simulated
        # Eğer dışarıdan transform gelmezse, varsayılanı biz belirleyelim
        self.transform = transform
        
        # Eğer transform yoksa ve eğitim modundaysak AĞIR Augmentation uygula
        if self.transform is None:
            if is_train:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    # --- Kaggle Taktikleri ---
                    transforms.RandomHorizontalFlip(p=0.5), # Yatay çevir
                    transforms.RandomVerticalFlip(p=0.5),   # Dikey çevir
                    transforms.RandomRotation(20),          # 20 derece döndür
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1), # Işıkla oyna
                    # -------------------------
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
            else:
                # Test/Validation için sadece sade işlem
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])

        self.image_paths = []
        self.labels = [] # Sampler için etiketleri tutmamız şart

        if self.simulated:
            self.length = 100
            # Simülasyonda rastgele etiketler üretelim ki sampler çalışabilsin
            self.labels = [torch.randint(0, 2, (1,)).item() for _ in range(self.length)]
        else:
            self.classes = ['benign', 'malignant']
            # Klasörleri tara
            for label_idx, class_name in enumerate(self.classes):
                class_dir = os.path.join(root_dir, class_name)
                if os.path.exists(class_dir):
                    valid_images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    for img_name in valid_images:
                        self.image_paths.append(os.path.join(class_dir, img_name))
                        self.labels.append(label_idx)
            
            self.length = len(self.image_paths)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.simulated:
            image = torch.randn(3, 224, 224)
            label = self.labels[idx] # Önceden üretilen etiketi kullan
            return image, label
        else:
            img_path = self.image_paths[idx]
            try:
                image = Image.open(img_path).convert("RGB")
                label = self.labels[idx]
                if self.transform:
                    image = self.transform(image)
                return image, label
            except Exception as e:
                print(f"Hata: {img_path} okunamadı. {e}")
                return torch.randn(3, 224, 224), 0

# ==========================================
# 3. YARDIMCI FONKSİYONLAR
# ==========================================
def model_to_bytes(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    return buffer.getvalue()

def bytes_to_state_dict(model_bytes):
    buffer = io.BytesIO(model_bytes)
    return torch.load(buffer, map_location=torch.device('cpu'), weights_only=True)