# Veri Temizleme Pipeline Akış Şeması

Aşağıdaki diyagram, `main.py` içindeki uçtan uca veri temizleme akışını göstermektedir.

```mermaid
flowchart TD
    A["OpenML Titanic Veri Seti\n(fetch_openml, v1, 7 sütun)"] --> B["outputs/ham_veri.csv\n(1309 satır, 7 sütun)"]
    A --> C["train_test_split\n(%80 Eğitim / %20 Yeni Veri, random_state=42)"]

    C --> D["Eğitim Verisi (%80)\n1047 satır"]
    C --> E["Yeni Veri (%20)\n262 satır"]

    D --> F["ColumnTransformer"]

    subgraph F_SUB["ColumnTransformer İç Yapısı"]
        direction TB
        subgraph NUM["Sayısal Pipeline (pclass, age, sibsp, parch, fare)"]
            N1["SimpleImputer(strategy='median')"] --> N2["AykiriDegerKirpici(carpan=1.5)\n(IQR Kırpma)"]
            N2 --> N3["StandardScaler()"]
        end

        subgraph CAT["Kategorik Pipeline (sex, embarked)"]
            K1["SimpleImputer(strategy='most_frequent')"] --> K2["OneHotEncoder\n(handle_unknown='ignore', sparse_output=False)"]
        end
    end

    F --> N1
    F --> K1

    N3 --> G["Birleştirilmiş Temiz Eğitim Matrisi\n(fit_transform, 1047 x 10)"]
    K2 --> G

    E --> L["Aynı Eğitilmiş Pipeline\n(sadece .transform(), 262 x 10)"]

    G --> H["outputs/temiz_veri.csv\n(1047 x 10)"]
    L --> M["outputs/temiz_yeni_veri_bonus.csv\n(262 x 10)"]

    G --> N["outputs/cleaned_dataset.csv\n(Birleşik: 1309 x 10)"]
    L --> N

    G --> I["outputs/once_sonra_raporu.json"]
    G --> J["outputs/dagilim_age.png"]
    G --> K["outputs/dagilim_fare.png"]
    N --> R["outputs/before_after_report.md\n(Eksik Değer, IQR Özeti, İstatistikler)"]
```
