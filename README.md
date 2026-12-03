# Nyugta- és számlafeldolgozó AI-lánc

A program fényképezett vagy szkennelt nyugtákból és számlákból kinyeri az eladó nevét, a dátumot, a tételeket, a
végösszeget és az ÁFA összegét. Három előtanított modellt kapcsol össze: a CLIP besorolja a képet, az EasyOCR felismeri
a szöveget, a Qwen2.5 7B nyelvi modell pedig JSON formátumú adatokat állít elő belőle. Az eredményt szabályok
ellenőrzik, és hiba esetén a nyelvi modell egyszer újra próbálkozhat.

## Dokumentáció

- [Projektdokumentáció](docs/dokumentacio.md): a feladat, a modellek, a felépítés, a saját fejlesztés, a tesztelés, a
  korlátok és a források
- [Telepítés és használat](docs/hasznalat.md): a lépések futtatása, a felület, a kiértékelés és a saját adatok
- [Kiértékelési jelentés](results/results.md): a mérések teljes táblázatai

## Gyorsindítás

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:7b
python scripts/fetch_samples.py

python -m pipeline.run data/samples/*.png     # teljes lánc, az eredmény az outputs/ mappába kerül
streamlit run app.py                          # felület: http://localhost:8501
```

## Főbb eredmények

| Mérés | Eredmény |
|---|---|
| Dokumentumtípus-besorolás pontossága (123 kép) | 80,5% |
| OCR karakterhiba-arány a CORD-on | 20,2% |
| OCR karakterhiba-arány a SROIE-n | 18,2% |
| Hibás válaszok kiszűrése az ellenőrzéssel (CORD) | 90,9% |
| Téves riasztások aránya az ellenőrzésnél (CORD) | 7,1% |
| Teljesen helyes dokumentumok önjavítás nélkül | 49,5% |
| Teljesen helyes dokumentumok önjavítással | 53,5% |
