# ResNet-18 ile sekiz evcil hayvan ırkının sınıflandırılması

Yapay Sinir Ağları · Final projesi · Soru 1

[Birleşik defteri Google Colab’da aç](https://colab.research.google.com/github/Sdesry/YapaySinirA2/blob/main/main.ipynb)

Oxford-IIIT Pet üzerinde sıfırdan eğitim, sabit ImageNet ağırlıkları, yalnız son katmanın eğitimi ve son blok grubunun ince ayarı karşılaştırılır. Kod, yedi deney defterinin birleştirilmiş sürümüdür. Özgün deneyler ayrı defterlerde yürütüldü.

## Çalıştırma

1. `main.ipynb` dosyasını Colab’da açın. İlk hücrede `MOD` seçin.
2. Özel teslim paketini kullanıyorsanız `KOK` alanına Drive köküne göre `results` ve `models` klasörlerinin üst klasörünü yazın. Örneğin `Dersler/Final_Soru1`. Özgün hesapta boş alan, `Yapay Sinir Ağları-2` altındaki tek uygun klasörü arar. Yerel Jupyter ortamında göreli yollar çalışma dizininden başlar.
3. **Tümünü çalıştır** komutunu kullanın. Colab'da Drive izni verin. Tek oturum kullanın. Kodun denetimleri Python assert ifadelerine dayanır. Optimizasyon bayrağını açmayın.

| MOD | Donanım | Kapsam |
|---|---|---|
| `kontrol` (varsayılan) | CPU | Özel paketteki tablo ve dosya bütünlüğünü okur. Sonuçları değiştirmez. |
| `tekrar` | CUDA GPU | Kontrolden sonra kayıtlı en iyi modelleri yükler. On koşunun ilk tahminleriyle yeniden hesaplanan sınıfları ve olasılıkları karşılaştırır. |
| `yeni` | CUDA GPU | Açık veri arşivlerinden başlayarak yedi aşamayı çalıştırır. Özel teslim paketi gerekmez. |

**Yalnız açık depoya erişiminiz varsa** `yeni` seçin. Boş KOK ile çıktı Drive’da `YSA_Calismalar/YSA_yeni/deney_01` altındadır. KOK doluysa `KOK/YSA_yeni/DENEY` kullanılır. Aynı ad kesintiden devam eder. Yeni koşu için farklı ad seçin. Tamamlanan aşama işaretlerini ve ilk test dosyalarını koruyun. Eğitimde son tamamlanan epoch kaydı kullanılır. Ek kopya adayı çıkarsa görseli inceleyin ve ilk hücrede KARARLAR sözlüğüne yazın. Referans ayrımının özeti değişirse birebir tekrar durur.

## Deney akışı

| Aşama | Kayıt | İçerik |
|---|---|---|
| 1 | results/kontrol | Kopya adayları, kararlar ve nihai split.csv. Eğitimde split_initial.csv kullanılmaz. |
| 2 | results/eda | 638 eğitim görüntüsünün dağılımları, RGB ve ön plan istatistikleri |
| 3 | results/mimari | Eş zamanlı maske dönüşümü, kırpma kaybı, mimari ve dondurma kontrolleri |
| 4 | results/egitim_v1 ve models/egitim_v1 | Doğrulama, epoch kayıtları ve dokuz en iyi ağırlık |
| 5 | results/test_v1 | Test planı, ilk tahminler, 512 boyutlu temsiller, metrikler ve hız |
| 6 | results/xai_v1 | Grad-CAM, 28 piksel pencere, maskeleme ve ara katman görselleri |
| 7 | results/dayaniklilik_v1 | Altı bozulma ailesi, on iki koşul ve 3.840 tahmin |

İlk üç aşamada özgün paket tarihli alt klasörler kullanır. Yeni çalıştırma aynı konumda kendi deneyine ait `run` alt klasörünü oluşturur. Her aşama için tek kayıt beklenir. `config.json` özgün koşunun referans ayarlarıdır. Defter tek başına çalışır, yeni koşunun ayarları ve SHA-256 kayıtları o koşu içinde oluşturulur.

## Yöntem ve çıktılar

638 eğitim, 160 doğrulama, 799 test. Persian_259 boş maske nedeniyle dışarıda bırakıldı. Great Pyrenees 173 ve 89 aynı görüntü olduğu için eğitimdeki 173 çıkarıldı. Kopya denetimi bilinen tüm örtüşmeleri garanti etmez.

1A tüm ağ, 1B sabit IMAGENET1K_V1 ağırlıkları ve sekiz logit, 1C yalnız FC, 1D aynı tohumun en iyi 1C kaydı üzerinden layer4 ve FC. 1B için ağırlık dosyası TorchVision tarafından indirilir. Sekiz hedef sınıf ImageNet’te bulunur. Ön eğitimle olası örtüşme göz önünde tutulmalıdır.

Tohumlar 42, 123 ve 2026. AdamW, çapraz entropi, batch 32, en fazla 25 epoch, sabır 5. En yüksek doğrulama makro F1 puanı kullanılır. Eşitlikte ilk epoch korunur. 1B tek kez değerlendirilir. Test öncesinde belirlenen 80 kimlik ve ortanca doğrulama koşuları açıklama ile dayanıklılık deneylerinde ortaktır. Ek hata örnekleri ana ortalamalara katılmaz.

`test_v1/ilk/*.npz` içinde train512 ve test512 satırları sırasıyla train_ids ve test_ids ile eşleşir. probs sütunları config içindeki sınıf sırasını kullanır. ms dizisi 32’lik gruplarda örnek başına milisaniye değerleridir. Yeniden çıkarımda ilk tahminler korunur. Sınıf değişikliği veya 0,001 üzerinde mutlak olasılık farkı varsa inceleme gerekir.

## Ortam ve maliyet

Özgün GPU ortamı Colab, Tesla T4, Python 3.13.18, CUDA 13.0, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130 ve FP32. Paket listesi `requirements.txt` içindedir. Yerel kurulumda uyumlu GPU sürücüsü ve Jupyter gerekir. Colab’da mevcut GPU paketlerini değiştirmeden önce sürümleri denetleyin. Farklı cihaz ve sürümlerde tam bit eşitliği garanti edilmez.

Özgün koşularda eğitim ve doğrulama toplamları tohum başına ortalama 1A için 40,71 sn, 1C için 6,56 sn, 1D için ek 12,23 sn ve 1C dahil 18,79 sn sürdü. Bunlar arşiv indirme, önbellek hazırlama, Drive yazımı, açıklama ve grafik üretimi hariç ölçümlerdir. 1B’de eğitim yoktur. Tam akışın duvar saati süresi ayrıca ölçülmedi.

## Kaynak ve katkı kaydı

- Dersin final yönergesi ve öğretim elemanının Veri_Sizintisi_Kontrol.ipynb A bölümü. İndirme, ayrım ve benzerlik taraması kodu uyarlanmıştır.
- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) · [Görüntüler](https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz) · [Anotasyonlar](https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz)
- [TorchVision ResNet-18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [ImageNet ağırlıkları](https://download.pytorch.org/models/resnet18-f37072fd.pth)
- [Grad-CAM, Selvaraju ve diğerleri, 2017](https://arxiv.org/abs/1610.02391)

Kod üretimi, birleştirme ve sonuç denetiminde ChatGPT desteği kullanıldı. Proje seçimi, Colab çalıştırmaları ve bilinen kopyanın görsel doğrulaması kullanıcı tarafından yapıldı. Öğrencinin kişisel katkı ve yorumları teslim raporunda ayrıca belirtilmelidir. Açık depoda veri arşivleri, özel sonuç dosyaları, model ağırlıkları veya öğrenci numarası yer almaz.
