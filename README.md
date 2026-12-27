# Veri Temizleme Pipeline

Bu proje, ham bir veri setini makine öğrenmesi modellerine hazır hâle getirmek için **scikit-learn** tabanlı, sade ve tekrarlanabilir bir veri temizleme hattı (`Pipeline`) sunar.

## 1. Problem Tanımı

Gerçek dünya veri setleri genellikle eksik değerler, aşırı uç (aykırı) değerler, farklı ölçeklere sahip sayısal sütunlar ve metin tabanlı kategorik değişkenler içerir. Bu sorunlar doğrudan modellere verildiğinde hatalara veya düşük performansa yol açar. Ayrıca temizleme parametrelerinin tüm veri üzerinde hesaplanması **veri sızıntısına (data leakage)** neden olur.

Bu projenin amacı; eksik değer doldurma, satır silmeden aykırı değer kırpma, ölçeklendirme ve kategorik kodlama adımlarını tek bir `ColumnTransformer` içinde birleştirerek eğitim verisine `fit_transform`, yeni gelen veriye ise yalnızca `transform` uygulayan anlaşılır bir boru hattı kurmaktır.

## 2. Veri Kaynağı

- **Veri Seti:** Titanic (`titanic`, OpenML v1)
- **Bağlantı:** https://www.openml.org/d/40945
- **Erişim Tarihi:** 27 Aralık 2026
- **Kullanılan Sütunlar (7 adet):** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`
- **Erişim Yöntemi:** `sklearn.datasets.fetch_openml(name="titanic", version=1, as_frame=True)` (hesap veya API anahtarı gerektirmez)

## 3. Kurulum ve Çalıştırma

Proje klasöründe aşağıdaki komutları çalıştırın:

```bash
pip install -r requirements.txt
python main.py
```

Çalıştırma tamamlandığında tüm çıktılar `outputs/` klasörüne kaydedilir:

- `outputs/ham_veri.csv` — OpenML'den indirilen ham veri (1309 satır, 7 sütun)
- `outputs/temiz_veri.csv` — `%80` eğitim verisine `fit_transform` uygulanmış temiz veri (1047 satır, 10 sütun)
- `outputs/temiz_yeni_veri_bonus.csv` — `%20` yeni veriye sadece `.transform()` uygulanmış bonus çıktı (262 satır, 10 sütun)
- `outputs/cleaned_dataset.csv` — Eğitim ve yeni veri çıktılarının veri sızıntısı olmadan birleştirilmiş hâli (1309 satır, 10 sütun)
- `outputs/once_sonra_raporu.json` — Önce/sonra sayısal özet raporu
- `outputs/before_after_report.md` — Detaylı eksik değer, IQR aykırı değer ve temel istatistik karşılaştırma raporu
- `outputs/dagilim_age.png` — `age` sütunu önce vs sonra histogram grafiği
- `outputs/dagilim_fare.png` — `fare` sütunu önce vs sonra histogram grafiği

Akış şeması için: [`docs/akis_semasi.md`](docs/akis_semasi.md)

## 4. Pipeline Adımları ve Gerekçeleri

Veri önce `train_test_split(test_size=0.2, random_state=42)` ile `%80` eğitim ve `%20` yeni veri olarak ayrılır. Böylece tüm istatistikler (medyan, mod, IQR sınırları, ortalama/standart sapma, kategoriler) yalnızca eğitim verisinden öğrenilir ve veri sızıntısı önlenir.

| Akış | Adım | Neden Gerekli? |
| :--- | :--- | :--- |
| Sayısal | `SimpleImputer(strategy="median")` | Eksik sayısal değerleri (`age`: 263, `fare`: 1) aykırı değerlerden az etkilenen ortanca (medyan) ile doldurur. |
| Sayısal | `AykiriDegerKirpici(carpan=1.5)` | IQR kuralı (`[Q1 - 1.5·IQR, Q3 + 1.5·IQR]`) dışındaki uç değerleri **satır silmeden** sınır değerlere kırpar; veri kaybını önler. |
| Sayısal | `StandardScaler()` | Tüm sayısal değişkenleri ortalama `0`, standart sapma `1` ölçeğine getirerek farklı birimlerin (ör. `age` ve `fare`) modeli dengesiz etkilemesini engeller. |
| Kategorik | `SimpleImputer(strategy="most_frequent")` | Eksik kategorik hücreleri (`embarked`: 2) en sık görülen değerle doldurur. |
| Kategorik | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` | `sex` ve `embarked` gibi metin sütunlarını makine öğrenmesi modellerinin işleyebileceği ikili (`0/1`) sütunlara dönüştürür ve yeni veride beklenmeyen kategori gelirse hata vermez. |
| Birleştirme | `ColumnTransformer` | Sayısal ve kategorik akışları tek bir çatı altında paralel çalıştırıp birleştirir. |

## 5. Önce / Sonra Sonuç Tablosu

Aşağıdaki değerler doğrudan `outputs/once_sonra_raporu.json` dosyasından alınmıştır:

| Metrik | Önce (Ham Veri) | Sonra (Temiz Eğitim Verisi) |
| :--- | :---: | :---: |
| Satır Sayısı | 1309 | 1047* |
| Sütun Sayısı | 7 | 10 |
| Eksik Hücre Sayısı | 266 | 0 |
| Eksik Değer Oranı | %2.90 | %0.00 |

*\*Satır sayısındaki fark satır silinmesinden değil, `%80` eğitim / `%20` yeni veri ayrımından kaynaklanır. Kalan `262` satır aynı eğitilmiş pipeline ile `.transform()` edilerek `outputs/temiz_yeni_veri_bonus.csv` dosyasına ve birleşik olarak `outputs/cleaned_dataset.csv` (`1309` satır, `10` sütun) dosyasına kaydedilmiştir.*

Ayrıntılı sütun bazlı aykırı değer özeti (eğitimde **510**, yeni veride **126**, toplam **636** kırpılan değer) ve temel istatistik karşılaştırması için [`outputs/before_after_report.md`](outputs/before_after_report.md) dosyasına bakabilirsiniz.

### Dağılım Grafikleri

- **Yaş (`age`) karşılaştırması:** [`outputs/dagilim_age.png`](outputs/dagilim_age.png) — Eksik yaş değerlerinin medyanla doldurulması nedeniyle merkezde belirgin bir yığılma ve IQR kırpma sınırlarında toplanma görülebilir.
- **Ücret (`fare`) karşılaştırması:** [`outputs/dagilim_fare.png`](outputs/dagilim_fare.png) — Ham veride `500` üzerine çıkan aşırı sağ kuyruk, satır silinmeden üst IQR sınırına kırpılmış ve ölçeklendirilmiştir.

## 6. Sınırlılıklar

1. **Çarpık ve sıfır ağırlıklı sütunlarda IQR etkisi:** `parch` sütununda verinin çoğu `0` olduğundan `Q1 = 0` ve `Q3 = 0` (`IQR = 0`) çıkar. Bu nedenle `AykiriDegerKirpici` tüm `parch` değerlerini `0.0` olarak kırpmış ve sütun sabit hâle gelmiştir.
2. **Medyan ile doldurmanın dağılımı etkilemesi:** `age` sütununda 263 eksik değer tek bir medyan değerle doldurulduğunda orta bölgede yapay bir sivrilme oluşur ve değişkenin doğal varyansı azalır.
3. **Kategorik ve sıralı özellik seçimi:** `pclass` (1., 2., 3. sınıf) sıralı bir kategorik değişken olmasına rağmen sayısal akışta işlenip ölçeklendirilmiştir; hedef değişken (`survived`) ise temizleme odaklı bu çalışmada kapsam dışı bırakılmıştır.
4. **Dış kaynak bağımlılığı:** Veri seti ilk çalıştırmada internet üzerinden OpenML'den indirilir; çevrimdışı ortamda yerel önbellek yoksa `veri_yukle()` hata verir.
