# Röntgen Görüntülerinden Kemik Kırığı Tespiti ve Bölgesel Lokalizasyonu

Bu proje, Atatürk Üniversitesi Derin Öğrenme dersi kapsamında geliştirilmiştir. Röntgen görüntüleri üzerinden kemik kırıklarının ikili sınıflandırmasını (fractured / not fractured) yapmak, farklı derin öğrenme mimarilerini karşılaştırmak ve Grad-CAM ile kırık bölgelerini görselleştirmek amaçlanmıştır.

## 1. Veri Seti ve Ön İşleme
- **Veri Seti:** Bone Fracture Binary Classification (Toplam 10.581 röntgen görüntüsü)
- **Bölümleme (Stratified):** %70 Eğitim (7.406) | %15 Doğrulama (1.587) | %15 Test (1.588)
- **Ön İşleme ve Veri Artırma:** `224x224` boyutlandırma, ImageNet istatistikleri ile normalizasyon, eğitim setinde `RandomHorizontalFlip(p=0.5)` ve `RandomRotation(15)`.

## 2. Kullanılan Modeller
- **Baseline:** 3 Evrişim Katmanlı Simple CNN
- **Transfer Learning (Frozen):** ResNet-18, ResNet-50, DenseNet-121, DenseNet-169
- **Fine-Tuning (Unfrozen Son Bloklar):** ResNet-50 (`layer4`) ve DenseNet-121 (`denseblock4`)

## 3. Kontrollü Hiperparametre Deneyleri (Doğrulama Kümesi - ResNet-50 Frozen)

| Experiment | Learning Rate | Dropout | Batch Size | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | 0.0010 | 0.4 | 32 | 0.8960 | 0.8883 | 0.9009 | 0.8946 | 0.9626 |
| LR = 0.0001 | 0.0001 | 0.4 | 32 | 0.8620 | 0.8479 | 0.8752 | 0.8613 | 0.9430 |
| LR = 0.00001 | 0.00001 | 0.4 | 32 | 0.7643 | 0.8183 | 0.6667 | 0.7348 | 0.8529 |
| Dropout = 0.2 | 0.0010 | 0.2 | 32 | 0.9004 | 0.8724 | 0.9331 | 0.9017 | 0.9651 |
| Dropout = 0.5 | 0.0010 | 0.5 | 32 | 0.9118 | 0.9544 | 0.8610 | 0.9053 | 0.9731 |
| **Batch Size = 16** | **0.0010** | **0.4** | **16** | **0.9193** | **0.9123** | **0.9241** | **0.9182** | **0.9789** |
| Batch Size = 64 | 0.0010 | 0.4 | 64 | 0.8897 | 0.8374 | 0.9614 | 0.8951 | 0.9763 |

## 4. Açıklanabilirlik (Grad-CAM) ve Hata Analizi
Modelin karar verirken röntgenlerin hangi bölgelerine odaklandığını göstermek için **Grad-CAM** kullanılmıştır. Üretilen ısı haritaları ile test setinden seçilen 5 doğru ve 5 yanlış sınıflandırılmış örnek `results/` klasöründe ve `report/` içindeki final raporunda ayrıntılı olarak analiz edilmiştir.

## 5. Proje Klasör Yapısı

```text
bone-fracture-detection-deep-learning/
├── README.md
├── requirements.txt
├── data/               # Veri seti açıklaması / bağlantısı
├── notebooks/          # Google Colab çalışma dosyası (.ipynb)
├── src/
│   ├── preprocessing.py # Veri bölümleme, Dataset ve DataLoader tanımları
│   ├── model.py         # SimpleCNN, ResNet ve DenseNet mimarileri
│   ├── train.py         # Eğitim döngüsü ve en iyi ağırlıkların kaydedilmesi
│   ├── evaluate.py      # Test metrikleri, ROC ve Confusion Matrix grafikleri
│   └── inference.py     # Grad-CAM ısı haritaları ve tekil görsel tahmini
├── models/             # Eğitilmiş model ağırlıkları (.pth) -> Drive bağlantısı
├── results/            # Tüm eğitim eğrileri, Confusion Matrix ve Grad-CAM çıktıları
└── report/             # Final raporu (.pdf) ve sunum (.pptx)

## 6. Büyük Dosyalar (Model Ağırlıkları ve Veri Seti)
GitHub dosya boyutu sınırı nedeniyle `.pth` ağırlık dosyaları ve ham veri seti harici bağlantılar üzerinden paylaşılmaktadır:
- **Eğitilmiş Model Ağırlıkları (`models/`):** [BURAYA GOOGLE DRIVE LİNKİNİ EKLE]
- **Veri Seti (Bone Fracture Binary Classification):** [BURAYA VERİ SETİ LİNKİNİ EKLE]

## 7. Tekrarlanabilirlik ve Ortam Bilgileri
- **Python Sürümü:** 3.10+
- **Framework:** PyTorch / Torchvision
- **Donanım / GPU:** Google Colab Tesla T4 GPU
- **Random Seed:** `42` (`random`, `numpy`, `torch`, `cudnn.deterministic = True`)
- **Temel Hiperparametreler:** `BCEWithLogitsLoss`, `Adam (weight_decay=1e-4)`, `Batch Size: 32`, `LR: 1e-3` (Transfer Learning) / `1e-4` (Fine-Tuning)

## 8. Kurulum ve Çalıştırma
```bash
git clone [https://github.com/dilanurozdemir/bone-fracture-detection-deep-learning.git](https://github.com/dilanurozdemir/bone-fracture-detection-deep-learning.git)
cd bone-fracture-detection-deep-learning
pip install -r requirements.txt
python src/train.py
```
Alternatif olarak `notebooks/` klasöründeki `.ipynb` dosyasını doğrudan Google Colab üzerinde çalıştırabilirsiniz.
