import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

# Test sonuçlarının olduğu ana klasör
RESULTS_DIR = "test_results"

def create_comparison_charts():
    # Tüm metrics.csv dosyalarını bul
    files = glob.glob(f"{RESULTS_DIR}/*/metrics.csv")
    
    if not files:
        print("HATA: Hiçbir test sonucu bulunamadı!")
        return

    summary_data = []

    plt.figure(figsize=(12, 6))

    # --- 1. Çizgi Grafiği (Zaman İçinde Öğrenme Karşılaştırması) ---
    for file in files:
        # Klasör adından test ismini al (Örn: Test_3_Hastane)
        test_name = os.path.basename(os.path.dirname(file))
        
        df = pd.read_csv(file)
        
        # Son Round verisini kaydet
        last_round = df.iloc[-1]
        summary_data.append({
            "Test": test_name,
            "Final Accuracy": last_round["Accuracy"],
            "Final Loss": last_round["Loss"],
            "Total Rounds": last_round["Round"]
        })
        
        # Grafiğe ekle
        plt.plot(df["Round"], df["Accuracy"], marker='o', label=test_name)

    plt.title("Farklı Hastane Sayılarında Öğrenme Performansı")
    plt.xlabel("Round (Tur)")
    plt.ylabel("Doğruluk (Accuracy %)")
    plt.legend()
    plt.grid(True)
    plt.savefig("Rapor_Karsilastirma_Cizgi.png")
    print("✅ Çizgi grafiği kaydedildi: Rapor_Karsilastirma_Cizgi.png")

    # --- 2. Sütun Grafiği (Final Sonuç Karşılaştırması) ---
    df_summary = pd.DataFrame(summary_data)
    df_summary = df_summary.sort_values("Test") # Sıralı olsun

    plt.figure(figsize=(10, 6))
    bars = plt.bar(df_summary["Test"], df_summary["Final Accuracy"], color=['#3498db', '#e74c3c', '#2ecc71'])
    
    plt.title("İstemci Sayısına Göre Final Doğruluk Oranları")
    plt.ylabel("Doğruluk (%)")
    plt.ylim(0, 100) # 0-100 arası yap
    
    # Sütunların üzerine sayı yaz
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f"%{yval:.2f}", ha='center', va='bottom', fontweight='bold')

    plt.savefig("Rapor_Karsilastirma_Sutun.png")
    print("✅ Sütun grafiği kaydedildi: Rapor_Karsilastirma_Sutun.png")
    
    print("\n📋 ÖZET TABLO:")
    print(df_summary)

if __name__ == "__main__":
    create_comparison_charts()