# CNN ile Sentetik Görüntüler Üzerinde Regresyon

Sentetik olarak üretilen 25×25 ikili (binary) görüntüler üzerinde, bir CNN regresyon
modelinin farklı geometrik/sayısal görevleri ne kadar iyi öğrenebildiğini inceleyen
bir çalışma. Her görev için **Optuna** ile hiperparametre optimizasyonu yapılır ve
modelin başarısı artan eğitim verisi boyutuna göre (200 / 400 / 800) karşılaştırılır.

## Görevler

Her görüntü 25×25'lik bir matristir; üzerinde rastgele yerleştirilmiş noktalar veya
kareler bulunur. Model, görüntüden tek bir sayısal değeri (regresyon hedefi) tahmin eder:

| Görev | Tahmin edilen değer |
|-------|---------------------|
| **TaskA** | İki nokta arasındaki Öklid mesafesi |
| **TaskB** | Birden çok nokta arasındaki **en küçük** ikili mesafe |
| **TaskC** | Birden çok nokta arasındaki **en büyük** ikili mesafe |
| **TaskD** | Görüntüdeki nokta sayısı |
| **TaskE** | Görüntüdeki kare (blok) sayısı |

## Yöntem

- **Model:** 2 evrişim + maxpool katmanı, ardından tam bağlı katmanlar ([`models/cnn_regressor.py`](models/cnn_regressor.py))
- **Hiperparametre optimizasyonu:** Optuna ile öğrenme oranı, batch boyutu ve epoch sayısı aranır (görev başına 10 deneme)
- **Değerlendirme:** Ayrı bir test kümesinde MSE ve MAE; eğitim/doğrulama kayıp eğrileri ve en iyi/en kötü tahmin örneklerinin görselleştirilmesi
- **Karşılaştırma:** Her görev üç farklı eğitim boyutuyla çalıştırılır; toplu MAE karşılaştırması üretilir

## Proje Yapısı

```
YZProje/
├── main.py                     # Eğitim + Optuna + değerlendirme döngüsü
├── models/
│   ├── cnn_regressor.py        # CNN regresyon modeli
│   └── data_generator.py       # Sentetik veri üretimi (TaskA–E)
├── datasets/                   # Üretilen .npz veri setleri (git'e dahil değil)
├── results/                    # Grafikler ve özet sonuçlar (git'e dahil değil)
└── requirements.txt
```

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt

# 1) Sentetik veri setlerini üret (datasets/ altına)
python models/data_generator.py

# 2) Tüm görevler için eğitimi ve değerlendirmeyi çalıştır
python main.py
```

Sonuçlar (kayıp eğrileri, tahmin grafikleri, `ozet_sonuclar.csv`) `results/` klasörüne yazılır.

## Notlar

- `datasets/` ve `results/` klasörleri yeniden üretilebilir oldukları için sürüm
  kontrolüne dahil edilmemiştir.
- GPU varsa PyTorch otomatik olarak kullanır; yoksa CPU üzerinde de çalışır.
