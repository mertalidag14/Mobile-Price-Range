# TeknoTahmin - RandomizedSearchCV ile model ayarı (bilgisayarda bir kez çalıştırılıyor)
#
# Sitedeki Random Forest, KNN ve XGBoost modellerinin en iyi parametrelerini RandomizedSearchCV ile arıyor ve
# en_iyi_ayarlar.json dosyasına kaydediyor. Site arama yapmıyor, sadece bu dosyayı okuyor: böylece Render'daki
# açılış süresi hiç uzamıyor (Render'ın ücretsiz planında işlemci çok zayıf, arama orada dakikalar sürerdi).
#
# Yöntem:
# - Site ile aynı veri hazırlığı ve aynı %80 eğitim / %20 test bölmesi kullanılıyor.
# - Arama SADECE eğitim setinde yapılıyor, test seti en sona kadar görülmüyor.
# - Puan: 5-fold cross-validation, 2 kez farklı karıştırmayla tekrarlanıyor (10 parça). Tek bir 5-fold'a göre
#   daha az şansa bağlı, çünkü eğitim setinde sadece ~775 telefon var.
# - Onlarca ayar denenince en yüksek puan biraz da şanstan geliyor. Bu yüzden aramanın en iyi 5 ayarı ve sitedeki
#   eski ayar, aramada hiç kullanılmamış yeni bir CV bölmesiyle tekrar puanlanıyor. Yeni ayar burada da eskisinden
#   iyiyse kullanılıyor; değilse eski ayar kalıyor.
# - ZANEDUSCV'nin kendi ayar yöntemi olduğu için ona dokunulmuyor.
#
# Çalıştırma (web_arayuzu klasöründe): python model_ayari.py
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from zaneduscv import ZANEDUSCVClassifier

TABAN = Path(__file__).resolve().parent
# app.py'deki ile aynı 10 donanım özelliği
OZELLIKLER = ["ram_capacity", "internal_memory", "battery_capacity", "processor_speed", "refresh_rate",
              "primary_camera_rear", "resolution_height", "screen_size", "5G_or_not", "fast_charging"]


def veri_hazirla():
    # app.py'deki veri_yukle() ile aynı adımlar
    df = pd.read_csv(TABAN / "gercek_telefonlar.csv")
    df["fast_charging"] = df["fast_charging"].fillna(0)
    ters = df["resolution_width"] > df["resolution_height"]
    df.loc[ters, ["resolution_width", "resolution_height"]] = df.loc[ters, ["resolution_height", "resolution_width"]].values
    for sutun in ["processor_speed", "num_cores", "battery_capacity", "primary_camera_front"]:
        df[sutun] = df[sutun].fillna(df[sutun].median())
    df = df[df["price"] <= df["price"].quantile(0.99)].reset_index(drop=True)
    df["segment"] = pd.qcut(df["price"], 4, labels=False)
    return df


# Sitede şu an kullanılan (elle / küçük grid ile seçilmiş) ayarlar: karşılaştırma için
ESKI = {
    "Random Forest": {"n_estimators": 500, "max_depth": 16},
    "KNN": {"n_neighbors": None, "weights": "uniform", "p": 2},  # k sitede GridSearchCV ile bulunuyordu (aşağıda)
    "XGBoost": {"n_estimators": 500, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8,
                "colsample_bytree": 0.8, "min_child_weight": 2},
}

# Aranan değerler. Random Forest'ta ağaç sayısı ve derinlik sınırlı tutuldu: model büyürse Render'ın 512 MB
# belleği ve sitedeki SHAP hesabı (1024 tahmin) zorlanır.
ARAMA_ALANI = {
    "Random Forest": {
        "n_estimators": [200, 300, 400, 500, 600],
        "max_depth": [None, 8, 10, 12, 14, 16, 18, 20],
        "min_samples_split": [2, 3, 4, 5, 6, 8, 10],
        "min_samples_leaf": [1, 2, 3, 4],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7],
        "criterion": ["gini", "entropy"],
        "class_weight": [None, "balanced"],
        "bootstrap": [True, False],
    },
    "KNN": {
        "n_neighbors": list(range(1, 41)),
        "weights": ["uniform", "distance"],
        "p": [1, 2],  # 1 = Manhattan, 2 = Öklid uzaklığı
    },
    "XGBoost": {
        "n_estimators": [200, 300, 400, 500, 600, 800],
        "max_depth": [2, 3, 4, 5, 6, 7],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 2, 3, 4, 5, 6, 8],
        "gamma": [0, 0.1, 0.25, 0.5, 1.0],
        "reg_lambda": [0.1, 0.5, 1, 2, 5, 10],
        "reg_alpha": [0, 0.01, 0.1, 0.5, 1],
    },
}
DENEME_SAYISI = {"Random Forest": 60, "KNN": 40, "XGBoost": 80}


def model_olustur(ad, ayar):
    if ad == "Random Forest":
        return RandomForestClassifier(**ayar, random_state=42, n_jobs=1)
    if ad == "KNN":
        return Pipeline([("olcek", StandardScaler()), ("knn", KNeighborsClassifier(**ayar))])
    return XGBClassifier(**ayar, random_state=42, n_jobs=1)


def arama_alani(ad):
    # KNN bir Pipeline içinde olduğu için parametre adlarının başına "knn__" geliyor
    return {f"knn__{k}": v for k, v in ARAMA_ALANI[ad].items()} if ad == "KNN" else ARAMA_ALANI[ad]


def main():
    baslangic = time.time()
    df = veri_hazirla()
    X, y = df[OZELLIKLER], df["segment"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)  # arama için
    kontrol_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)  # seçimi doğrulamak için
    print(f"{len(df)} telefon · eğitim {len(X_tr)} · test {len(X_te)}\n")

    # KNN'in eski k değeri: sitede olduğu gibi 1-29 arası tek sayılarla 5-fold GridSearchCV
    eski_k = GridSearchCV(model_olustur("KNN", {}), {"knn__n_neighbors": list(range(1, 30, 2))}, cv=5,
                          scoring="accuracy").fit(X_tr, y_tr).best_params_["knn__n_neighbors"]
    ESKI["KNN"]["n_neighbors"] = eski_k

    kayit, eski_modeller, yeni_modeller = {}, [], []
    for ad in ["Random Forest", "KNN", "XGBoost"]:
        t0 = time.time()
        # 1. adım: RandomizedSearchCV, arama alanından rastgele seçilen ayarları 5-fold CV x 2 ile puanlıyor
        arama = RandomizedSearchCV(model_olustur(ad, {}), arama_alani(ad), n_iter=DENEME_SAYISI[ad], cv=cv,
                                   scoring="accuracy", n_jobs=-1, random_state=42).fit(X_tr, y_tr)
        # 2. adım: çok ayar denenince en yüksek CV puanı biraz şansa bağlı çıkıyor. Bu yüzden en iyi 5 ayar ve
        # sitedeki eski ayar, hiç kullanılmamış YENİ bir bölmeyle (5-fold CV x 3, farklı karıştırma) tekrar puanlanıyor
        # ve en iyisi seçiliyor. Eşitlikte eski ayar kalıyor.
        sirali = np.argsort(arama.cv_results_["rank_test_score"], kind="stable")[:5]
        adaylar = [ESKI[ad]] + [{k.removeprefix("knn__"): v for k, v in arama.cv_results_["params"][i].items()}
                                for i in sirali]
        puanlar = [cross_val_score(model_olustur(ad, a), X_tr, y_tr, cv=kontrol_cv, scoring="accuracy",
                                   n_jobs=-1).mean() for a in adaylar]
        secilen = adaylar[int(np.argmax(puanlar))]  # argmax eşitlikte ilkini (eski ayarı) seçer

        eski_mdl = model_olustur(ad, ESKI[ad]).fit(X_tr, y_tr)
        yeni_mdl = model_olustur(ad, secilen).fit(X_tr, y_tr)
        eski_modeller.append(eski_mdl)
        yeni_modeller.append(yeni_mdl)
        kayit[ad] = {
            "ayarlar": secilen,
            "cv_once": round(float(puanlar[0]), 4), "cv_sonra": round(float(max(puanlar)), 4),
            "test_once": round(float(eski_mdl.score(X_te, y_te)), 4),
            "test_sonra": round(float(yeni_mdl.score(X_te, y_te)), 4),
            "denenen_ayar": DENEME_SAYISI[ad],
            "aramanin_en_iyi_cv_puani": round(float(arama.best_score_), 4),
            "yeni_ayar_secildi": secilen is not adaylar[0],
        }
        k = kayit[ad]
        print(f"{ad:14s} CV %{k['cv_once'] * 100:.1f} → %{k['cv_sonra'] * 100:.1f}   "
              f"test %{k['test_once'] * 100:.1f} → %{k['test_sonra'] * 100:.1f}   ({time.time() - t0:.0f} sn)")
        print(f"{'':14s} aramanın en iyisi %{arama.best_score_ * 100:.1f} · kontrol puanları "
              + " ".join(f"%{p * 100:.1f}" for p in puanlar))
        print(f"{'':14s} {secilen}")

    # Ortak karar (oylama) da bu modellerle değişiyor: ZANEDUSCV iki tarafta da aynı
    zan = ZANEDUSCVClassifier(random_state=0).fit(X_tr, y_tr)

    def oylama(modeller):
        olas = np.mean([m.predict_proba(X_te) for m in modeller + [zan]], axis=0)
        return float((olas.argmax(axis=1) == y_te.values).mean())

    kayit["Ortak karar"] = {"test_once": round(oylama(eski_modeller), 4), "test_sonra": round(oylama(yeni_modeller), 4)}
    k = kayit["Ortak karar"]
    print(f"{'Ortak karar':14s} test %{k['test_once'] * 100:.1f} → %{k['test_sonra'] * 100:.1f}")

    sonuc = {
        "aciklama": "model_ayari.py ile bulunan ayarlar: RandomizedSearchCV (eğitim setinde 5-fold CV x 2), sonra en iyi 5 "
                    "ayar ve eski ayar yeni bir 5-fold CV x 3 bölmesiyle tekrar puanlandı. cv_* = bu kontrol puanları, "
                    "test_* = %20 test seti. Site sadece 'ayarlar' kısmını okuyor.",
        "modeller": kayit,
    }
    (TABAN / "en_iyi_ayarlar.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nen_iyi_ayarlar.json kaydedildi ({time.time() - baslangic:.0f} sn)")


if __name__ == "__main__":
    main()
