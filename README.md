# Röntgen Görüntülerinden Kemik Kırığı Tespiti ve Bölgesel Lokalizasyonu
Dilanur Özdemir — Atatürk Üniversitesi, Yapay Zekâ ve Veri Mühendisliği, Derin Öğrenmeye Giriş Dersi

## Proje
10.581 görüntü, %70/%15/%15 tabakalı bölümleme, Simple CNN ve dört ImageNet mimarisi, iki fine-tuning deneyi, hiperparametre ve ablation deneyleri, Grad-CAM. Klinik kullanım için doğrulanmamıştır.

## Veri ve ağırlıklar
- [Google Drive veri seti](https://drive.google.com/drive/folders/1MKiHa1kl8_fY2xW8rpdiepXy75QC41xs?usp=sharing)
- [Veri erişimi ve kurulum](data/README.md)
- [Google Drive model ağırlıkları](https://drive.google.com/drive/folders/1uFMFPpgDbhuXlJKpuZgKdvO1NzM5Gw3-?usp=sharing)
- [Model ağırlıkları kurulum talimatları](models/README.md)
- [Orijinal notebook](notebooks/bone_fracture_detection.ipynb)
- [Kayıtlı sonuçlar](results/)
- [Raporlar](report/)

## Hocanın projeyi çalıştırması
Python 3.13 ortamı önerilir. Orijinal deney: Tesla T4, CUDA 13.0, seed 42. PyTorch CUDA kurulumu için https://pytorch.org/get-started/locally/ adresindeki uygun komutu kullanın. requirements.txt notebook'ta kayıtlı sürümlere dayanır; platforma uygun paket bulunabilirliği ayrıca kontrol edilmelidir.

```bash
git clone https://github.com/dilanurozdemir/bone-fracture-detection-deep-learning.git
cd bone-fracture-detection-deep-learning
python -m pip install -r requirements.txt
```

Veri setini `data/dataset` altına, ağırlıkları `models` altına açın. Eğitim yapmadan tahmin:
```bash
python -m src.inference --model resnet50 --weights models/resnet50.pth --image "ornek.jpg" --gradcam
```
Test değerlendirmesi:
```bash
python -m src.evaluate --data data/dataset --model resnet50 --weights models/resnet50.pth
```
İsteğe bağlı yeniden eğitim ve deneyler:
```bash
python -m src.train --data data/dataset --model resnet50
python -m src.train --data data/dataset --model densenet121_finetuned
python -m src.train --data data/dataset --experiment hyperparameters
python -m src.train --data data/dataset --experiment ablation
```
Windows veya bellek sorunlarında `--workers 0` kullanılabilir. Yeniden eğitim eski ağırlıkların üzerine yazmaz. Notebook Colab'da açılabilir; Drive bağlandıktan sonra Adım 2 ve 4'teki BASE_PATH ve manuel örnek yolları kendi ortamınıza göre düzenlenmelidir. Kayıtlı çıktıları incelemek için yeniden eğitim gerekmez.

## Deney koşulları ve sonuçlar
Adam, BCEWithLogitsLoss, batch 32, learning rate 0.001, weight decay 0.0001, 10 epoch; fine-tuning 5 epoch ve lr 0.0001. En düşük doğrulama kaybı checkpoint'i seçilir. Simple CNN %84,82; ResNet-50 %92,38; ResNet-18 %93,32; DenseNet-121 %94,14; DenseNet-169 %95,59; ResNet-50 FT %99,37; DenseNet-121 FT %99,75 test doğruluğu (orijinal notebook).
## Sınırlılıklar
Dosya tarama sırası ve RNG akışı farklı ortamda değişebilir; orijinal bölümlerin birebir yeniden üretimi garanti edilmez. Benzer görüntülerin farklı kümelerde bulunması olasıdır. Grad-CAM kutuları yaklaşık aktivasyon bölgeleridir, gerçek kutu etiketleri yoktur. Modüler komutlar orijinal notebook'tan uyarlanmıştır; eğitim tekrar çalıştırılmamıştır. Hata analizi ve tüm özgün karşılaştırma grafikleri notebook'ta korunur.
