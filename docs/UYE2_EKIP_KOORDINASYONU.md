# Fashion-MNIST · Üye 2 ile dosya ve sonuç paylaşımı

Üye 2 olarak Separable CNN, EfficientNetB0, derinlik/dropout deneyleri ve sekiz ana modelin verimlilik karşılaştırmasından sorumluyum. Bu belge hangi aşamada birbirimizden hangi dosyaları beklediğimizi gösterir.

## Üye 1 ile veri ve model uyumu

**5 Aralık 2026 · Veri teslimi doğrulandı.** Üye 1'in `49c493e` commit'indeki manifest ve indeksler yerel Üye 2 dalına alındı. Keras Fashion-MNIST verisiyle seed 42 bölünmesi tekrar hesaplanarak iki indeks dizisinin birebir aynı olduğu doğrulandı. Her sınıfta 5.000 eğitim, 1.000 doğrulama ve 1.000 test örneği var. Piksel SHA-256 karşılaştırmasında altı kopya/çakışma sayacı da sıfır çıktı. Benzer ama farklı piksel değerleri taşıyan görüntüler bu kontrolün kapsamı dışında.

İki modelde de doğrulama ve test batch'leri orijinal görüntülere Üye 1'in ön işlemesi uygulanarak elde edilen değerlerle eşleşti. Sekizer gerçek eğitim görüntüsüyle ileri geçişte her model (8, 10) olasılık üretti. EfficientNetB0 bu giriş kontrolünde çevrimdışı başlangıç ağırlıklarıyla çalıştırıldı. Kaydırma yalnızca eğitim batch'lerine uygulanıyor; interpolasyon bilinear, dolgu sabit sıfır. Tekrar çalıştırmak için proje kökünde `python -m pytest -q tests/test_member2_shared_data.py` komutunu kullan.

- **Gerçek eğitimden önce senden beklediklerim:** Seed 42 ile hazırlanmış 50.000 eğitim ve 10.000 doğrulama indeksinin yolları, onaylı manifest, bölümler arası veri sızıntısı kontrolünün sonucu ve veri yükleme/ön işleme kodunun Git commit'i. Resmî 10.000 test görüntüsü final değerlendirmesi için ayrılır. Dosya biçimleri [veri sözleşmesinde](DATA_CONTRACT.md).
- **Sana bildireceğim ilk sonuç:** Aynı manifest ve kod sürümüyle iki modelden birer gerçek batch alacağım. Separable CNN için 28×28×1, float32, [0,1]; EfficientNetB0 için 96×96×3, üç özdeş kanal, float32, [0,255] bekliyorum. Etiketler 0–9 arası tamsayı olmalı. Görüntü ve etiket örneklerini inceleyip sonucu paylaşacağım.
- **E01 ve E02 karşılaştırması:** İki temel modelde 32 ve 64 filtreli blokları, pooling'i, sınıflandırma katmanlarını, dropout 0,3'ü ve eğitim ayarlarını eşleştirelim. Eğitim sonrası E02 koşu kimliğini ve doğrulama özetini paylaşacağım. Ortak benchmark için senden E01/E03/E04 model dosyalarının ve metadata kayıtlarının yollarını bekliyorum.

## Üye 3 ile değerlendirme ve benchmark

- **İlk E02 tamamlandığında:** En iyi modelin Drive yolunu, aynı koşunun metadata yolunu, koşu kimliğini ve kullanılan ön işleme sürümünü paylaşacağım. Önce validation verisinde modelin açıldığını, sınıf sırasını ve tahmin biçimini birlikte doğrulayalım.
- **E05 ve E06 tamamlandığında:** Her aşamanın kendi en iyi modelini paylaşacağım. E06 için başlangıç olarak kullanılan E05 koşusu da kayıtlı olacak. Üç model de görüntü başına aynı sırada 10 sınıf olasılığı üretir.
- **Nihai ölçümde:** Senden E07/E08 model ve metadata yollarını bekliyorum. Sen seçilmiş modelleri ortak test kümesinde değerlendirirken ben E01–E08 dosyalarının boyutlarını ve tek görüntü gecikmesini aynı cihazda ölçeceğim. [Benchmark kayıt biçimi ve ölçüm protokolü](BENCHMARK_PROTOCOL.md).

## Gerçek koşu tamamlandığında paylaşım kaydı

Aşağıdaki satırları onaylanan koşuların bilgileriyle dolduracağım. Model ve metadata yolları aynı koşuya ait olmalı. Drive klasörüne ekip üyelerinin erişebilmesi gerekir.

| Deney | Koşu kimliği | En iyi .keras dosyası | metadata.json | Alıcı |
|---|---|---|---|---|
| E02 · Separable CNN | — | — | — | Üye 1 ve Üye 3 |
| E05 · EfficientNetB0 frozen | — | — | — | Üye 3 |
| E06 · EfficientNetB0 fine-tuning | — | — | — | Üye 3 |

A03 ve A04 sonuçlarını E02 ile karşılaştırarak ayrı bir kontrollü deney tablosunda raporlayacağım. Üç koşu için aynı split, seed, eğitim bütçesi ve seçim kuralını kullanacağım. Nihai rapora karşılaştırma tablosunu, eğitim eğrilerini, benchmark sonuçlarını ve katkı kaydımı ekleyeceğim.
