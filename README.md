# Federe Öğrenme ile Cilt Lezyonu Sınıflandırma

**TÜBİTAK 2209-A** kapsamında geliştirilen, hasta görüntülerini merkezi sunucuya taşımadan dağıtıktaki istemcilerde model eğitimi yapan **PyTorch + FastAPI** tabanlı federe öğrenme (Federated Learning) sistemi.

## Temel Mimari & Sonuçlar

- **Model & Eğitim:** İstemci düğümlerinde ImageNet ön-eğitimli **ResNet-18** modeli, `WeightedRandomSampler` ve veri artırma (döndürme, çevirme, renk kaydırma) ile yerel olarak eğitilir; sunucuda **FedAvg** ile küresel ağırlıklar birleştirilir (istemci tarafında FedProx yakınlık terimi `μ=0,01` destekli).
- **Veri Seti & Performans:** HAM10000 cilt lezyonu veri seti üzerinde 2 sınıflı sınıflandırmada **`%84` doğruluk (accuracy)** ve **`0,85` F1** skoru elde edildi.
- **Canlı İzleme:** `dashboard.py` üzerinden Streamlit + Plotly arayüzüyle tur bazlı kayıp/doğruluk metrikleri anlık takip edilir.

## Dosya Yapısı

- `server.py` — FastAPI tabanlı merkezi koordinatör (`FedAvg` ağırlık birleştirme, `metrics.csv` kaydı, global model dağıtımı)
- `client.py` — İstemci eğitim düğümü (`--rank`, `--total-clients`, `--real-data`, `--data-path` parametreleri)
- `common.py` — `ResNet-18` model tanımı, `SkinCancerDataset` sınıfı ve `torch.save`/`BytesIO` ağırlık serileştirme yardımcıları
- `dashboard.py` — Streamlit & Plotly canlı eğitim izleme paneli
- `evaluate.py` — Eğitilmiş küresel model için confusion matrix ve classification report üretimi
- `create_report_charts.py` — Deney sonuçlarından görsel rapor grafikleri oluşturma

## Kurulum ve Çalıştırma

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. **Merkezi sunucuyu başlatın:**
   ```bash
   python server.py --min-clients 2 --experiment-name deneme_1 --port 8000
   ```
2. **İstemcileri çalıştırın (ayrı terminallerde):**
   ```bash
   python client.py --rank 0 --total-clients 2 --server http://localhost:8000
   python client.py --rank 1 --total-clients 2 --server http://localhost:8000
   ```
3. **Canlı paneli açın:**
   ```bash
   streamlit run dashboard.py
   ```
