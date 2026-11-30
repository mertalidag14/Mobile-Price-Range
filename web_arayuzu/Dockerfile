FROM python:3.13-slim

WORKDIR /app

# XGBoost'un çalışması için gereken OpenMP kütüphanesi
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py aciklama.py logolar.py gercek_telefonlar.csv en_iyi_ayarlar.json ./
COPY .streamlit ./.streamlit
COPY fontlar ./fontlar
# Mert Ali Dağ'ın algoritması ZANEDUSCV (github.com/mertalidag14/ZANEDUSCV) dosyaları
COPY zaneduscv ./zaneduscv

# Modeller imaj hazırlanırken bir kez eğitilip kaydediliyor: site uykudan uyanınca yeniden eğitim yok, açılış hızlı
COPY on_egitim.py ./
RUN python on_egitim.py

# Render, uygulamanın dinlemesi gereken portu PORT değişkeniyle verir
ENV PORT=8501
# Python'un bellek parçalanmasını azaltır: Render'ın ücretsiz planındaki 512 MB sınırı aşılıp sunucu yeniden başlamasın
ENV MALLOC_ARENA_MAX=2
EXPOSE 8501

CMD streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true
