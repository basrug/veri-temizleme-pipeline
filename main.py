# -*- coding: utf-8 -*-
"""
Veri Temizleme Hattı (Pipeline) Projesi
OpenML Titanic veri setini indirir, temizler, raporlar ve görselleştirir.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Çıktıların kaydedileceği klasör
CIKTI_KLASORU = "outputs"

# Veri setinden seçilecek sütunlar
SECILEN_SUTUNLAR = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
SAYISAL_SUTUNLAR = ["pclass", "age", "sibsp", "parch", "fare"]
KATEGORIK_SUTUNLAR = ["sex", "embarked"]


def veri_yukle():
    """OpenML'den Titanic veri setini indirir ve ham halini CSV olarak kaydeder."""
    os.makedirs(CIKTI_KLASORU, exist_ok=True)

    # Hesap veya API anahtarı gerektirmeden OpenML'den veriyi çek
    veri = fetch_openml(name="titanic", version=1, as_frame=True)

    # Sadece çalışacağımız 7 sütunu seç ve kopyasını al
    ham_df = veri.frame[SECILEN_SUTUNLAR].copy()

    # Ham veriyi dosyaya kaydet
    ham_yol = os.path.join(CIKTI_KLASORU, "ham_veri.csv")
    ham_df.to_csv(ham_yol, index=False)

    # Temel bilgileri ekrana yazdır
    eksik_oran = ham_df.isna().sum().sum() / ham_df.size * 100
    print("=== HAM VERİ ÖZETİ ===")
    print(f"Satır sayısı      : {ham_df.shape[0]}")
    print(f"Sütun sayısı      : {ham_df.shape[1]}")
    print(f"Eksik değer oranı : %{eksik_oran:.2f}")
    print(f"Kaydedilen dosya  : {ham_yol}\n")

    return ham_df


class AykiriDegerKirpici(BaseEstimator, TransformerMixin):
    """IQR yöntemine göre aykırı değerleri satır silmeden alt/üst sınıra kırpar."""

    def __init__(self, carpan=1.5):
        # 1.5 değeri standart Tukey IQR kuralıdır
        self.carpan = carpan

    def fit(self, X, y=None):
        # Veriyi sayısal NumPy dizisine çevir
        dizi = np.asarray(X, dtype=float)

        # Her sütun için 1. çeyrek (Q1), 3. çeyrek (Q3) ve IQR hesapla
        q1 = np.percentile(dizi, 25, axis=0)
        q3 = np.percentile(dizi, 75, axis=0)
        iqr = q3 - q1

        # Alt ve üst sınırları kaydet (yeni veride aynı sınırlar kullanılacak)
        self.alt_sinir_ = q1 - self.carpan * iqr
        self.ust_sinir_ = q3 + self.carpan * iqr
        return self

    def transform(self, X):
        # Sınırların dışındaki değerleri alt/üst sınıra çek (satır silinmez)
        dizi = np.asarray(X, dtype=float)
        return np.clip(dizi, self.alt_sinir_, self.ust_sinir_)

    def get_feature_names_out(self, input_features=None):
        # ColumnTransformer'ın sütun isimlerini koruyabilmesi için
        if input_features is None:
            return np.array(
                [f"x{i}" for i in range(self.alt_sinir_.shape[0])], dtype=object
            )
        return np.asarray(input_features, dtype=object)


def pipeline_olustur(sayisal_sutunlar, kategorik_sutunlar):
    """Sayısal ve kategorik sütunlar için tek bir ColumnTransformer hattı kurar."""
    # Sayısal akış: Eksik doldur -> Aykırı değer kırp -> Ölçeklendir
    sayisal_akis = Pipeline(
        steps=[
            ("eksik_doldur", SimpleImputer(strategy="median")),
            ("aykiri_kirp", AykiriDegerKirpici(carpan=1.5)),
            ("olcekle", StandardScaler()),
        ]
    )

    # Kategorik akış: En sık değerle doldur -> One-Hot Encoding uygula
    kategorik_akis = Pipeline(
        steps=[
            ("eksik_doldur", SimpleImputer(strategy="most_frequent")),
            (
                "kodla",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    # İki akışı tek bir ColumnTransformer içinde birleştir
    temizleme_hatti = ColumnTransformer(
        transformers=[
            ("sayisal", sayisal_akis, sayisal_sutunlar),
            ("kategorik", kategorik_akis, kategorik_sutunlar),
        ]
    )

    return temizleme_hatti


def rapor_ve_grafik_uret(ham_df, temiz_df):
    """Önce/sonra JSON raporunu ve dağılım histogram grafiklerini kaydeder."""
    os.makedirs(CIKTI_KLASORU, exist_ok=True)

    # Eksik değer istatistiklerini hesapla
    ham_eksik_hucre = int(ham_df.isna().sum().sum())
    ham_eksik_oran = round(ham_eksik_hucre / ham_df.size * 100, 2)

    temiz_eksik_hucre = int(temiz_df.isna().sum().sum())
    temiz_eksik_oran = round(temiz_eksik_hucre / temiz_df.size * 100, 2)

    # Rapor sözlüğünü oluştur ve JSON olarak kaydet
    rapor = {
        "once": {
            "satir_sayisi": int(ham_df.shape[0]),
            "sutun_sayisi": int(ham_df.shape[1]),
            "eksik_hucre_sayisi": ham_eksik_hucre,
            "eksik_deger_orani_yuzde": ham_eksik_oran,
        },
        "sonra": {
            "satir_sayisi": int(temiz_df.shape[0]),
            "sutun_sayisi": int(temiz_df.shape[1]),
            "eksik_hucre_sayisi": temiz_eksik_hucre,
            "eksik_deger_orani_yuzde": temiz_eksik_oran,
        },
        "not": (
            "Satır sayısındaki fark satır silinmesinden değil, "
            "%80 eğitim / %20 yeni veri (train_test_split) ayrımından kaynaklanır."
        ),
    }

    rapor_yol = os.path.join(CIKTI_KLASORU, "once_sonra_raporu.json")
    with open(rapor_yol, "w", encoding="utf-8") as dosya:
        json.dump(rapor, dosya, ensure_ascii=False, indent=2)

    # age ve fare için "önce vs sonra" histogramlarını çiz
    for sutun, baslik_adi in [("age", "Yaş (age)"), ("fare", "Ücret (fare)")]:
        fig, eksenler = plt.subplots(1, 2, figsize=(10, 4))

        # Sol grafik: Ham veri (eksik değerler çizimde hariç tutulur)
        eksenler[0].hist(
            ham_df[sutun].dropna(), bins=30, color="#d9534f", edgecolor="white"
        )
        eksenler[0].set_title(f"{baslik_adi} - Önce (Ham Veri)")
        eksenler[0].set_xlabel(sutun)
        eksenler[0].set_ylabel("Kişi Sayısı")
        eksenler[0].grid(axis="y", alpha=0.3)

        # Sağ grafik: Temizlenmiş, kırpılmış ve ölçeklendirilmiş eğitim verisi
        eksenler[1].hist(
            temiz_df[sutun], bins=30, color="#2e8b57", edgecolor="white"
        )
        eksenler[1].set_title(f"{baslik_adi} - Sonra (Temiz & Ölçekli)")
        eksenler[1].set_xlabel(f"{sutun} (z-skoru)")
        eksenler[1].set_ylabel("Kişi Sayısı")
        eksenler[1].grid(axis="y", alpha=0.3)

        fig.suptitle(f"{baslik_adi} Dağılım Karşılaştırması", fontsize=12)
        fig.tight_layout()

        grafik_yol = os.path.join(CIKTI_KLASORU, f"dagilim_{sutun}.png")
        fig.savefig(grafik_yol, dpi=150)
        plt.close(fig)

    print("=== RAPOR VE GRAFİKLER OLUŞTURULDU ===")
    print(f"Rapor    : {rapor_yol}")
    print(f"Grafik 1 : {os.path.join(CIKTI_KLASORU, 'dagilim_age.png')}")
    print(f"Grafik 2 : {os.path.join(CIKTI_KLASORU, 'dagilim_fare.png')}\n")


def main():
    """Tüm veri temizleme akışını baştan sona çalıştırır."""
    # 1. Ham veriyi indir ve kaydet
    ham_df = veri_yukle()

    # 2. Veri sızıntısını önlemek için önce %80 eğitim / %20 yeni veri ayır
    egitim_df, yeni_veri_df = train_test_split(
        ham_df, test_size=0.2, random_state=42
    )

    # 3. Pipeline'ı oluştur
    pipeline = pipeline_olustur(SAYISAL_SUTUNLAR, KATEGORIK_SUTUNLAR)

    # 4. Eğitim verisine fit_transform uygula (öğren ve dönüştür)
    temiz_egitim_dizi = pipeline.fit_transform(egitim_df)

    # Okunabilir sütun isimleri al (ör. "sayisal__age" -> "age")
    ham_isimler = pipeline.get_feature_names_out()
    sutun_isimleri = [isim.split("__", 1)[-1] for isim in ham_isimler]

    # Temiz eğitim verisini DataFrame olarak kaydet
    temiz_egitim_df = pd.DataFrame(temiz_egitim_dizi, columns=sutun_isimleri)
    temiz_yol = os.path.join(CIKTI_KLASORU, "temiz_veri.csv")
    temiz_egitim_df.to_csv(temiz_yol, index=False)

    # 5. Bonus: Aynı eğitilmiş pipeline'ı yeni gelen %20 veriye sadece .transform() ile uygula
    temiz_yeni_dizi = pipeline.transform(yeni_veri_df)
    temiz_yeni_df = pd.DataFrame(temiz_yeni_dizi, columns=sutun_isimleri)
    yeni_yol = os.path.join(CIKTI_KLASORU, "temiz_yeni_veri_bonus.csv")
    temiz_yeni_df.to_csv(yeni_yol, index=False)

    # 6. Özet bilgileri ekrana yazdır
    temiz_eksik_oran = temiz_egitim_df.isna().sum().sum() / temiz_egitim_df.size * 100
    print("=== TEMİZLENMİŞ VERİ ÖZETİ ===")
    print(f"Eğitim verisi (fit_transform) : {temiz_egitim_df.shape[0]} satır, {temiz_egitim_df.shape[1]} sütun")
    print(f"Yeni veri (sadece transform)  : {temiz_yeni_df.shape[0]} satır, {temiz_yeni_df.shape[1]} sütun")
    print(f"Eksik değer oranı (sonra)     : %{temiz_eksik_oran:.2f}")
    print(f"Kaydedilen eğitim dosyası     : {temiz_yol}")
    print(f"Kaydedilen bonus dosya        : {yeni_yol}\n")

    # 7. Rapor ve grafikleri üret
    rapor_ve_grafik_uret(ham_df, temiz_egitim_df)


if __name__ == "__main__":
    main()
