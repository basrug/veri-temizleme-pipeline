# Geliştirme Notları

## Ne denedim, ne yanlış gitti, nasıl düzelttim?

1. Projeyi kurarken önce terminalde `python --version` komutunu çalıştırdım ancak Windows Store kısayolu olan `python.exe` erişim hatası verdi; gerçek kurulumun `%LOCALAPPDATA%\Python\bin\python.exe` altında olduğunu bulup komutları doğrudan onunla çalıştırdım.
2. Özel `AykiriDegerKirpici` sınıfını `ColumnTransformer` içine eklediğimde sütun isimlerini temiz şekilde geri alabilmek için `get_feature_names_out` metodunu da eklemem gerektiğini fark ettim ve bu sayede temiz CSV başlıkları sorunsuz oluştu.
3. `ColumnTransformer.get_feature_names_out()` çıktıları `sayisal__age` gibi öneklerle geldiği için grafik fonksiyonu `"age"` sütununu bulamayacaktı; bu yüzden sütun isimlerini `isim.split("__", 1)[-1]` ile sadeleştirdim.
4. İlk `main.py` denemelerinde kısıtlı ortamda `fetch_openml` ağ erişimi ve `scikit_learn_data` / `matplotlib` önbellek klasörüne yazma izni takıldı; paket kurulumu ve veri indirme adımını izinli ortamda çalıştırarak `outputs/` altındaki tüm dosyaları eksiksiz ürettim.
5. Aykırı değer sayılarını raporlamak istediğimde `AykiriDegerKirpici` sınıfını karmaşıklaştırmak yerine pipeline içindeki eğitilmiş `SimpleImputer` ve `AykiriDegerKirpici` adımlarını kullanarak `aykiri_deger_ozeti_hesapla()` yardımcı fonksiyonunu yazdım ve sonuçları hem konsola hem `outputs/before_after_report.md` raporuna aktardım.
6. Üretilen çıktıları incelerken `parch` sütunundaki tüm değerlerin `0.0` olduğunu fark ettim ve bunun `Q1 = 0`, `Q3 = 0` (`IQR = 0`) olduğu için gerçekleştiğini doğruladım; kodu gereksiz karmaşıklaştırmamak adına bu gerçek gözlemi `README.md` sınırlılıklarında ve `outputs/before_after_report.md` notunda açıkça belgeledim.
7. Son olarak `outputs/dagilim_age.png` ve `outputs/dagilim_fare.png` grafiklerini gözle kontrol ederek medyan doldurma ve sağ kuyruk kırpma etkisinin net göründüğünü doğruladım ve `outputs/cleaned_dataset.csv` (`1309 × 10`) içinde hiç `NaN` veya `inf` kalmadığını test ettim.
