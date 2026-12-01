# Nyugta- és számlafeldolgozó AI-lánc

Fényképezett vagy szkennelt nyugtákból és számlákból strukturált adatokat (eladó, dátum, tételek, végösszeg, ÁFA)
előállító rendszer, amely három előtanított AI-modellt kapcsol össze, és az eredményt szabályokkal ellenőrzi.

```
kép → CLIP (nyugta / számla / egyéb) → OpenCV + EasyOCR → Qwen2.5 7B (JSON) → ellenőrzés + önjavítás → eredmény
```

## Dokumentáció

- [**Projektdokumentáció**](docs/dokumentacio.md): a probléma, a modellek, a felépítés, a saját fejlesztés, a
  tesztelés, a korlátok és a források
- [**Telepítés és használat**](docs/hasznalat.md): minden lépés futtatása, felület, kiértékelés, saját adatok
- [**Kiértékelési jelentés**](results/results.md): a teljes mérés táblázatai

## Gyorsindítás

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:7b
python scripts/fetch_samples.py

python -m pipeline.run data/samples/*.png     # teljes lánc → outputs/
streamlit run app.py                          # felület: http://localhost:8501
```

## Főbb eredmények

| Mérés | Eredmény |
|---|---|
| Dokumentumtípus-besorolás pontossága (123 kép) | 80,5% |
| OCR karakterhiba-arány, CORD / SROIE | 20,2% / 18,2% |
| Hibás válaszok kiszűrése az ellenőrzéssel (CORD) | 90,9%, téves riasztás 7,1% |
| Teljesen helyes dokumentumok, önjavítás nélkül → vele | 49,5% → 53,5% |
