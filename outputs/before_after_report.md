# Veri Temizleme Öncesi / Sonrası Raporu

Bu rapor `main.py` çalıştırıldığında otomatik olarak üretilir.
Pipeline yalnızca **%80 eğitim verisi** üzerinde eğitilmiş (`fit_transform`),
kalan **%20 yeni veriye** ise veri sızıntısını önlemek için yalnızca `.transform()` uygulanmıştır.

## 1. Genel Karşılaştırma

| Metrik | Önce (Ham Veri) | Sonra (Temizlenmiş Veri) |
| :--- | :---: | :---: |
| Satır Sayısı | 1309 | 1309 |
| Sütun Sayısı | 7 | 10 |
| Eksik Değer Sayısı | 266 | 0 |
| Eksik Değer Oranı | %2.90 | %0.00 |
| Kırpılan Aykırı Değer (Toplam) | - | 636 |

- `outputs/temiz_veri.csv` (eğitim, `fit_transform`): **1047** satır, **10** sütun
- `outputs/temiz_yeni_veri_bonus.csv` (yeni veri, `transform`): **262** satır, **10** sütun
- `outputs/cleaned_dataset.csv` (birleşik temiz çıktı): **1309** satır, **10** sütun

## 2. Sütun Bazlı Eksik Değer Özeti (İşlem Öncesi)

| Sütun | Eksik Değer Sayısı |
| :--- | :---: |
| `pclass` | 0 |
| `sex` | 0 |
| `age` | 263 |
| `sibsp` | 0 |
| `parch` | 0 |
| `fare` | 1 |
| `embarked` | 2 |

İşlem sonrasında tüm sütunlarda eksik değer sayısı **0**'dır.

## 3. Aykırı Değer (IQR) Tespiti ve Kırpma Özeti

Sınırlar `Q1 - 1.5 * IQR` ve `Q3 + 1.5 * IQR` formülüyle **yalnızca eğitim verisinden** hesaplanmıştır. Satır silme yapılmamış, uç değerler sınırlara kırpılmıştır.

| Sütun | Alt Sınır | Üst Sınır | Eğitim (Alt / Üst / Toplam) | Yeni Veri (Alt / Üst / Toplam) |
| :--- | :---: | :---: | :---: | :---: |
| `pclass` | 0.50 | 4.50 | 0 / 0 / **0** | 0 / 0 / **0** |
| `age` | 2.50 | 54.50 | 29 / 48 / **77** | 5 / 19 / **24** |
| `sibsp` | -1.50 | 2.50 | 0 / 47 / **47** | 0 / 10 / **10** |
| `parch` | 0.00 | 0.00 | 0 / 249 / **249** | 0 / 58 / **58** |
| `fare` | -27.10 | 66.30 | 0 / 137 / **137** | 0 / 34 / **34** |

- Eğitim verisinde kırpılan toplam aykırı değer: **510**
- Yeni veride kırpılan toplam aykırı değer: **126**
- Genel toplam kırpılan aykırı değer: **636**

## 4. Kodlama ve Ölçekleme Özeti

- **Sayısal akış:** `SimpleImputer(strategy="median")` → `AykiriDegerKirpici(carpan=1.5)` → `StandardScaler()`
- **Kategorik akış:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **Çıktı sütunları (10):** `pclass`, `age`, `sibsp`, `parch`, `fare`, `sex_female`, `sex_male`, `embarked_C`, `embarked_Q`, `embarked_S`

## 5. Temel İstatistikler Karşılaştırması (Sayısal Sütunlar)

### Önce (Ham Veri)

| Sütun | Ort. (mean) | Std. (std) | Min | Medyan (50%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pclass` | 2.29 | 0.84 | 1.00 | 3.00 | 3.00 |
| `age` | 29.88 | 14.41 | 0.17 | 28.00 | 80.00 |
| `sibsp` | 0.50 | 1.04 | 0.00 | 0.00 | 8.00 |
| `parch` | 0.39 | 0.87 | 0.00 | 0.00 | 9.00 |
| `fare` | 33.30 | 51.76 | 0.00 | 14.45 | 512.33 |

### Sonra (Kırpılmış & StandardScaler Uygulanmış Veri)

| Sütun | Ort. (mean) | Std. (std) | Min | Medyan (50%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pclass` | -0.00 | 1.00 | -1.55 | 0.84 | 0.84 |
| `age` | 0.02 | 1.00 | -2.22 | -0.08 | 2.14 |
| `sibsp` | -0.03 | 0.99 | -0.63 | -0.63 | 2.96 |
| `parch` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `fare` | -0.01 | 1.01 | -1.19 | -0.48 | 2.04 |

> **Not:** `parch` sütununda değerlerin büyük çoğunluğu `0` olduğu için `Q1 = 0` ve `Q3 = 0` (`IQR = 0`) çıkar. Bu nedenle `AykiriDegerKirpici` tüm `parch` değerlerini `0.0` sınırına kırpar ve sütun sabit hâle gelir.
