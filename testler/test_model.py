# Birim ve entegrasyon testleri: segment sınırları (sınır değer analizi), ortak karar ve
# veri -> model -> doğruluk zinciri
import ast
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from conftest import WEB
from test_veri import OZELLIKLER

KAYNAK = (WEB / "app.py").read_text(encoding="utf-8")


def siteden_al(ad, **ortam):
    """app.py'yi (yani bütün siteyi) çalıştırmadan içindeki tek bir fonksiyonu/sınıfı alır."""
    dugum = next(n for n in ast.parse(KAYNAK).body if getattr(n, "name", None) == ad)
    dugum.decorator_list = []
    exec(compile(ast.Module([dugum], []), "app.py", "exec"), ortam)
    return ortam[ad]


@pytest.fixture(scope="module")
def hazir_veri():
    # veri_yukle() sitedeki temizleme fonksiyonunun kendisi
    marka = next(n for n in ast.parse(KAYNAK).body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MARKA_ADI")
    marka_adi = ast.literal_eval(marka.value)
    return siteden_al("veri_yukle", pd=pd, TABAN=WEB, MARKA_ADI=marka_adi)()


def test_temizleme_sonrasi_970_telefon(hazir_veri):
    df, _ = hazir_veri
    assert len(df) == 970
    assert df[OZELLIKLER].notna().all().all()


def test_ters_cozunurluk_kalmiyor(hazir_veri):
    df, _ = hazir_veri
    assert (df["resolution_height"] >= df["resolution_width"]).all()


@pytest.mark.parametrize("sinir_no, fark, segment", [
    (1, 0, 0), (1, 1, 1),   # 12.999 ₹ Düşük'te kalır, 13.000 ₹ Orta'ya geçer
    (2, 0, 1), (2, 1, 2),
    (3, 0, 2), (3, 1, 3),
])
def test_segment_sinir_degerleri(hazir_veri, sinir_no, fark, segment):
    _, sinirlar = hazir_veri
    fiyat = sinirlar[sinir_no] + fark
    assert int(pd.cut([fiyat], sinirlar, labels=False, include_lowest=True)[0]) == segment


def test_en_dusuk_ve_en_yuksek_fiyat_disarida_kalmiyor(hazir_veri):
    df, sinirlar = hazir_veri
    s = pd.cut([df["price"].min(), df["price"].max()], sinirlar, labels=False, include_lowest=True)
    assert list(s) == [0, 3]


def test_ortak_karar_olasiliklarin_ortalamasi():
    class Sahte:
        def __init__(self, p):
            self.p = np.array([p])

        def predict_proba(self, X):
            return self.p

    ortak = siteden_al("OrtakKarar", np=np)([Sahte([.6, .4, 0, 0]), Sahte([.2, .4, .4, 0])])
    assert np.allclose(ortak.predict_proba(None), [[.4, .4, .2, 0]])
    assert np.allclose(ortak.predict_proba(None).sum(), 1)


def test_veriden_modele_dogruluk(hazir_veri):
    # Entegrasyon: CSV -> temizleme -> bölme -> sitedeki ayarlarla Random Forest -> test doğruluğu
    df, _ = hazir_veri
    ayar = json.loads((WEB / "en_iyi_ayarlar.json").read_text(encoding="utf-8"))["modeller"]["Random Forest"]
    X_tr, X_te, y_tr, y_te = train_test_split(df[OZELLIKLER], df["segment"], test_size=0.2, random_state=42,
                                              stratify=df["segment"])
    mdl = RandomForestClassifier(**ayar["ayarlar"], random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    tahmin = mdl.predict(X_te)
    assert accuracy_score(y_te, tahmin) == pytest.approx(ayar["test_sonra"], abs=0.02)
    # İki ya da üç segment birden kayan ("uzak") hatalar test setinin %2'sini geçmemeli.
    # Şu an 194 telefonda 3 tane var; ikisi, ucuza satılan amiral gemisi Poco F1'in iki varyantı.
    uzak = (np.abs(tahmin - y_te.to_numpy()) > 1).mean()
    assert uzak <= 0.02
