# Model ağırlıkları

[Google Drive — model ağırlıkları](https://drive.google.com/drive/folders/1uFMFPpgDbhuXlJKpuZgKdvO1NzM5Gw3-?usp=sharing)

Klasörden model_weights.zip arşivini (veya ayrı .pth dosyalarını) indirin. Arşiv zaten models/ klasörünü içerir; proje köküne açın. models/models/ şeklinde iç içe klasör oluşturmayın.

- `simple_cnn.pth`
- `resnet50.pth`
- `resnet18.pth`
- `densenet121.pth`
- `densenet169.pth`
- `resnet50_finetuned.pth`
- `densenet121_finetuned.pth`

Proje kökünden örnek tahmin:
```bash
python -m src.inference --model resnet50 --weights models/resnet50.pth --image ornek.jpg --gradcam
```
Ağırlıklar yeniden eğitim gerektirmez. Drive erişimi ve uçtan uca çalışma ayrıca doğrulanmalıdır.
