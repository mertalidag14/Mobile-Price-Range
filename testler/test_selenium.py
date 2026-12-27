# Sistem testleri (kara kutu): siteyi gerçek bir Chrome tarayıcısında açıp kullanıcının yaptığı işlemleri yapıyor.
# Çalıştırma:  pytest testler/test_selenium.py -v
# Her senaryonun beklenen ve gerçekleşen sonucu testler/sonuclar/selenium_sonuclari.csv dosyasına,
# ekran görüntüleri testler/sonuclar/ klasörüne yazılıyor.
import csv
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

import pandas as pd
import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from conftest import WEB

SONUC = WEB.parent / "testler" / "sonuclar"
KAYITLAR = []


@pytest.fixture(scope="module")
def adres():
    """Siteyi boş bir portta başlatır, testler bitince kapatır."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    surec = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", f"--server.port={port}",
                              "--server.headless=true", "--browser.gatherUsageStats=false"], cwd=WEB,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2)
            break
        except OSError:
            time.sleep(0.5)
    yield f"http://127.0.0.1:{port}/"
    surec.terminate()
    surec.wait(timeout=20)


@pytest.fixture
def tarayici():
    ayar = webdriver.ChromeOptions()
    for a in ["--headless=new", "--no-sandbox", "--disable-dev-shm-usage", "--window-size=1400,1000", "--lang=tr"]:
        ayar.add_argument(a)
    if os.environ.get("CHROME_BIN"):
        ayar.binary_location = os.environ["CHROME_BIN"]
    servis = webdriver.ChromeService(os.environ["CHROMEDRIVER"]) if os.environ.get("CHROMEDRIVER") else None
    d = webdriver.Chrome(options=ayar, service=servis)
    yield d
    d.quit()


@pytest.fixture(scope="module", autouse=True)
def rapor():
    SONUC.mkdir(exist_ok=True)
    yield
    with open(SONUC / "selenium_sonuclari.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Senaryo", "Girdi", "Beklenen", "Gerçekleşen", "Sonuç", "Süre (sn)"])
        w.writerows(KAYITLAR)


def bekle(d, kosul, sure=180):
    return WebDriverWait(d, sure, poll_frequency=0.2).until(kosul)


def ac(d, url):
    d.get(url)
    bekle(d, EC.presence_of_element_located((By.CSS_SELECTOR, 'input[aria-label^="📱 Telefon adı"]')))
    sakin(d)


def sakin(d):
    """Streamlit yeniden çizimi bitirene kadar bekler."""
    time.sleep(0.4)
    bekle(d, lambda x: not x.find_elements(By.CSS_SELECTOR, '[data-testid="stStatusWidget"]'))


def govde(d):
    return d.find_element(By.TAG_NAME, "body").text


def ortala(d, eleman):
    d.execute_script("arguments[0].scrollIntoView({block:'center'})", eleman)
    time.sleep(0.4)


def tikla(d, eleman):
    ortala(d, eleman)
    d.execute_script("arguments[0].click()", eleman)
    sakin(d)


def sekme(d, ad):
    tikla(d, next(s for s in d.find_elements(By.CSS_SELECTOR, '[role="tab"]') if ad in s.get_attribute("textContent")))


def isim_yaz(d, metin):
    kutu = d.find_element(By.CSS_SELECTOR, 'input[aria-label^="📱 Telefon adı"]')
    kutu.send_keys(metin, Keys.ENTER)
    sakin(d)


def dogrula(no, girdi, beklenen, gerceklesen, kosul, bas):
    """Sonucu önce rapora yazar, sonra doğrular: başarısız senaryo da raporda görünür."""
    KAYITLAR.append([no, girdi, beklenen, gerceklesen, "Geçti" if kosul else "Kaldı", f"{time.time() - bas:.1f}"])
    assert kosul, f"{no}: beklenen = {beklenen} | gerçekleşen = {gerceklesen}"


def sonuc_karti(d):
    return bekle(d, EC.presence_of_element_located((By.ID, "tahmin-sonucu")))


def test_s1_acilis_ve_ana_sekmeler(adres, tarayici):
    bas = time.time()
    ac(tarayici, adres)
    adlar = [s.get_attribute("textContent") for s in tarayici.find_elements(By.CSS_SELECTOR, '[role="tab"]')]
    bulunan = [a for a in ["Fiyat Tahmini", "Telefon Bul", "Hocayı Yen", "Proje"] if any(a in x for x in adlar)]
    hata = len(tarayici.find_elements(By.CSS_SELECTOR, '[data-testid="stException"]'))
    tarayici.save_screenshot(str(SONUC / "s1_acilis.png"))
    dogrula("S1", "Ana sayfa adresi", "4 ana sekme, 0 hata kutusu", f"{len(bulunan)} ana sekme, {hata} hata kutusu",
            len(bulunan) == 4 and hata == 0, bas)


def test_s2_hizli_dene_ile_tahmin(adres, tarayici):
    bas = time.time()
    ac(tarayici, adres)
    tikla(tarayici, next(b for b in tarayici.find_elements(By.TAG_NAME, "button") if b.text.strip() == "Apple iPhone 13"))
    kart = sonuc_karti(tarayici)
    ortala(tarayici, kart)
    tarayici.save_screenshot(str(SONUC / "s2_tahmin.png"))
    ana = kart.find_element(By.CSS_SELECTOR, ".ana").text
    dogrula("S2", "“Apple iPhone 13” hızlı deneme düğmesi", "Segment: Çok yüksek", f"Segment: {ana.split(' ', 1)[1]}",
            "Çok yüksek" in ana, bas)


def test_s3_kayitli_olmayan_telefon(adres, tarayici):
    bas = time.time()
    ac(tarayici, adres)
    isim_yaz(tarayici, "Nokta X9000")
    metin = govde(tarayici)
    ortala(tarayici, tarayici.find_element(By.CSS_SELECTOR, '[data-testid="stAlert"]'))
    tarayici.save_screenshot(str(SONUC / "s3_gecersiz.png"))
    uyari = "Bu isimde telefon bulunamadı" in metin
    kart = len(tarayici.find_elements(By.ID, "tahmin-sonucu"))
    dogrula("S3", "Ad: “Nokta X9000” (veri setinde yok)", "Türkçe uyarı, tahmin kartı yok",
            f"{'Uyarı çıktı' if uyari else 'Uyarı yok'}, {kart} tahmin kartı", uyari and kart == 0, bas)


def test_s4_ada_gore_arama_sayisi(adres, tarayici):
    veri = pd.read_csv(WEB / "gercek_telefonlar.csv")
    veri = veri[veri["price"] <= veri["price"].quantile(0.99)]
    beklenen = int(veri["model"].str.contains("iphone", case=False).sum())
    bas = time.time()
    ac(tarayici, adres)
    isim_yaz(tarayici, "iPhone")
    bulunan = int(re.search(r"Uyan telefonlar \((\d+)\)", govde(tarayici)).group(1))
    tarayici.save_screenshot(str(SONUC / "s4_arama.png"))
    dogrula("S4", "Ad: “iPhone”", f"{beklenen} telefon (veri setinden sayıldı)", f"{bulunan} telefon",
            bulunan == beklenen, bas)


def test_s5_paylasma_linki_ve_model_secimi(adres, tarayici):
    bas = time.time()
    ac(tarayici, adres + "?tel=Samsung%20Galaxy%20S23&ram=8&depo=128&model=XGBoost")
    kart = sonuc_karti(tarayici)
    ilk = kart.find_element(By.CSS_SELECTOR, ".guven").text
    tikla(tarayici, next(b for b in tarayici.find_elements(By.CSS_SELECTOR, '[data-testid="stButtonGroup"] button')
                         if b.text.startswith("KNN")))
    bekle(tarayici, lambda d: "KNN" in d.find_element(By.CSS_SELECTOR, "#tahmin-sonucu .guven").text)
    son = tarayici.find_element(By.CSS_SELECTOR, "#tahmin-sonucu .guven").text
    ortala(tarayici, tarayici.find_element(By.ID, "tahmin-sonucu"))
    tarayici.save_screenshot(str(SONUC / "s5_model_secimi.png"))
    dogrula("S5", "Paylaşma linki (Galaxy S23, XGBoost), ardından KNN seçimi", "Önce XGBoost, sonra KNN güveni",
            f"“{ilk}”, sonra “{son}”", "XGBoost" in ilk and "KNN" in son, bas)


def test_s6_butce_alt_siniri(adres, tarayici):
    # En ucuz telefon 3.499 ₹ x 0,54 = 1.889 TL. Sınırın hemen altı ve hemen üstü deneniyor.
    bas = time.time()
    ac(tarayici, adres)
    sekme(tarayici, "Telefon Bul")
    sekme(tarayici, "Bütçeme Göre")

    def butce_yaz(miktar):
        kutu = tarayici.find_element(By.CSS_SELECTOR, 'input[aria-label^="💰 Bütçen"]')
        ortala(tarayici, kutu)
        kutu.send_keys(Keys.CONTROL, "a")
        kutu.send_keys(str(miktar), Keys.ENTER)
        sakin(tarayici)
        return govde(tarayici)

    alt = "en ucuz telefon" in butce_yaz(1889)
    ust = re.search(r"(\d+) telefon bu bütçeye uyuyor", butce_yaz(1890))
    tarayici.save_screenshot(str(SONUC / "s6_butce.png"))
    dogrula("S6", "Bütçe: 1.889 TL ve 1.890 TL", "1.889: uyarı; 1.890: en az 1 telefon",
            f"1.889: {'uyarı' if alt else 'uyarı yok'}; 1.890: {ust.group(1) if ust else 0} telefon",
            alt and ust is not None and int(ust.group(1)) >= 1, bas)


def test_s7_hocayi_yen_durum_gecisi(adres, tarayici):
    bas = time.time()
    ac(tarayici, adres)
    sekme(tarayici, "Hocayı Yen")
    tikla(tarayici, tarayici.find_element(By.CSS_SELECTOR, ".st-key-oyun_basla button"))
    bekle(tarayici, EC.presence_of_element_located((By.CSS_SELECTOR, ".oyun-kart")))
    once = "Doğru cevap" in govde(tarayici).replace("DOĞRU CEVAP", "Doğru cevap")
    tikla(tarayici, tarayici.find_element(By.CSS_SELECTOR, ".st-key-oyun_s1 button"))
    cevap = bekle(tarayici, EC.presence_of_element_located((By.CSS_SELECTOR, ".oyun-cevaplar")))
    ortala(tarayici, cevap)
    tarayici.save_screenshot(str(SONUC / "s7_oyun.png"))
    tikla(tarayici, tarayici.find_element(By.CSS_SELECTOR, ".st-key-oyun_sonraki button"))
    bekle(tarayici, lambda d: "Tur 2/10" in d.find_element(By.CSS_SELECTOR, ".oyun-skor .tur").get_attribute("textContent"))
    tur = tarayici.find_element(By.CSS_SELECTOR, ".oyun-skor .tur").get_attribute("textContent")
    dogrula("S7", "Oyunu başlat, “Orta” cevabı, sonraki telefon", "Cevap önce gizli, sonra açık; Tur 2/10",
            f"Cevap önce {'açık' if once else 'gizli'}, sonra açık; {tur}", not once and tur == "Tur 2/10", bas)


def test_s8_bozuk_ve_zararli_link(adres, tarayici):
    bas = time.time()
    ac(tarayici, adres + "?tel=%3Cscript%3Ewindow.xss%3D1%3C/script%3E&ram=-5&depo=abc&model=yok")
    calisti = tarayici.execute_script("return window.xss === 1")
    hata = len(tarayici.find_elements(By.CSS_SELECTOR, '[data-testid="stException"]'))
    tarayici.save_screenshot(str(SONUC / "s8_bozuk_link.png"))
    dogrula("S8", "Linkte <script> etiketi, ram=-5, depo=abc", "Betik çalışmaz, 0 hata kutusu",
            f"Betik {'çalıştı' if calisti else 'çalışmadı'}, {hata} hata kutusu", not calisti and hata == 0, bas)


def test_s9_telefon_ekrani(adres, tarayici):
    bas = time.time()
    tarayici.execute_cdp_cmd("Emulation.setDeviceMetricsOverride",
                             {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True})
    ac(tarayici, adres + "?tel=Apple%20iPhone%2013&ram=4&depo=128")
    kart = sonuc_karti(tarayici)
    ortala(tarayici, kart)
    tasma = tarayici.execute_script("return document.documentElement.scrollWidth - window.innerWidth")
    genislik = kart.rect["width"]
    tarayici.save_screenshot(str(SONUC / "s9_mobil.png"))
    dogrula("S9", "390 × 844 piksel ekran", "Yatay taşma 0 piksel", f"Yatay taşma {max(tasma, 0)} piksel",
            tasma <= 0 and genislik <= 390, bas)
