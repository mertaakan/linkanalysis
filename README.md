# Proje 4.3: Web Arama ve Bağlantı Analizi (PageRank & HITS Algoritmaları)

Yönlü web grafları üzerinde **PageRank** ve **HITS** (Hub ve Authority) algoritmalarının `NumPy` ile sıfırdan uygulanmasını, sönümleme faktörü α, Spider Trap ve Dead End senaryolarının deneysel analizini içeren dönem projesidir. Sonuçlar `NetworkX` ve `pytest` birim testleriyle doğrulanmakta, ayrıca parametrelerin canlı incelenebildiği etkileşimli bir **Streamlit** simülatörü sunulmaktadır.

- **Hazırlayan:** Mert Akan – 23YOBİ1009
- **GitHub Deposu:** https://github.com/mertaakan/linkanalysis

## Ön Koşullar

- **Python:** `3.10` veya üzeri
- **Git:** Depoyu klonlamak için kurulu olmalıdır
- **Ek Sistem Bağımlılıkları:** Yok

## Kurulum

1. Depoyu klonlayın ve proje dizinine girin:
   ```bash
   git clone https://github.com/mertaakan/linkanalysis.git
   cd linkanalysis
   ```

2. Sanal ortam oluşturun ve aktifleştirin:
   ```bash
   python3 -m venv .venv
   ```
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```bash
     .venv\Scripts\Activate.ps1
     ```

3. Gerekli Python paketlerini yükleyin:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Ortam değişkenleri:** Proje herhangi bir API anahtarı veya `.env` dosyası gerektirmez.

## Veri ve Model Hazırlığı

- Harici bir veri seti veya model indirmeye gerek yoktur. Normal, Spider Trap ve Dead End sentetik web grafları `src/graph.py` modülü içinde otomatik olarak üretilir.

## Çalıştırma

1. **Deneyleri ve grafikleri çalıştırmak için:**
   ```bash
   python -m src.experiments
   ```
   - **Beklenen çıktı:** Konsolda α yakınsama, Spider Trap, Dead End ve NetworkX doğrulama farkları yazdırılır; deney grafikleri `report/figures/` klasörüne `.png` olarak kaydedilir.

2. **Birim testlerini çalıştırmak için:**
   ```bash
   pytest -v
   ```
   - **Beklenen çıktı:** `tests/test_algorithms.py` içindeki 6 birim testinin tamamının `6 passed` olarak geçmesi.

3. **Streamlit simülatörünü başlatmak için:**
   ```bash
   python -m streamlit run app.py
   ```
   - **Beklenen çıktı:** Yerel sunucu başlar ve etkileşimli simülatör arayüzüne tarayıcıdan `http://localhost:8501` adresinden erişilir.

## Proje Yapısı

```text
linkanalysis/
├── README.md
├── requirements.txt
├── .gitignore
├── pytest.ini
├── app.py
├── report/
│   ├── figures/
│   └── technical_report.md
├── src/
│   ├── graph.py
│   ├── pagerank.py
│   ├── hits.py
│   └── experiments.py
└── tests/
    └── test_algorithms.py
```
