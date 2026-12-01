# Telepítés és használat

## Követelmények

Linux vagy WSL2, Python 3.10+, ajánlott NVIDIA GPU (CPU-n is fut, lassabban), [Ollama](https://ollama.com).

## Telepítés

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen2.5:7b                  # ~4,7 GB
python scripts/fetch_samples.py         # mintaképek: CORD, szintetikus magyar nyugta és számla, fotók
```

A CLIP, az EasyOCR és az adatkészletek első használatkor automatikusan letöltődnek. Minden parancs a projekt
gyökeréből, aktivált `.venv`-vel futtatandó.

## A teljes lánc

```bash
python -m pipeline.run data/samples/*.png data/samples/*.jpg
python -m pipeline.run kep.jpg --no-retry --no-clahe --no-deskew   # egyes részek kikapcsolása az összehasonlításhoz
```

Minden képhez létrejön egy `outputs/<kép>/` mappa:

| Fájl | Tartalom |
|---|---|
| `00_input.*` | az eredeti kép másolata |
| `01_classify.json` | dokumentumtípus, valószínűségek |
| `02_ocr.json`, `02_ocr.txt` | felismert sorok, szavak, dobozok, megbízhatóság / nyers szöveg |
| `02_preprocessed.png`, `02_overlay.png` | előfeldolgozott kép / felismert szövegdobozok (piros: bizonytalan) |
| `03_extract.json` | a nyelvi modell első válasza |
| `04_validate.json` | talált hibák, újrapróbálkozás, javította-e |
| `05_result.json` | összefoglaló: állapot, végleges adatok, figyelmeztetések, futásidők |

Állapotok: `ok`, `warnings`, `invalid`, `not_a_document`, `error`.

## A lépések külön-külön

```bash
python -m pipeline.classify data/samples/*.jpg --out outputs                              # 1. besorolás
python -m pipeline.ocr data/samples/synthetic_receipt_hu.png --show-text --out outputs     # 2. OCR
python -m pipeline.extract outputs/synthetic_receipt_hu                                    # 3. kinyerés
python -m pipeline.validate outputs/synthetic_receipt_hu                                   # 4. ellenőrzés
```

A 3. és a 4. lépés a korábbi lépések mentett kimenetéből dolgozik. A `pipeline.validate --no-retry` csak ellenőriz,
újrapróbálkozás nélkül.

## Felület

```bash
streamlit run app.py      # http://localhost:8501
```

Az oldalsávban lehet képet feltölteni vagy mintát választani, és ugyanott kapcsolható ki-be az újrapróbálkozás, a
CLAHE és a ferdeségjavítás. A lépések eredményei külön füleken jelennek meg.

## Kiértékelés

```bash
python -m eval.evaluate --limit 50 --cls-per-class 50 --ocr-ablation 20   # ~25 perc → results/
python -m eval.evaluate --resume                                          # megszakadt futás folytatása
python -m eval.evaluate --skip-classifier --datasets own --limit 100      # csak a saját nyugták kiértékelése
```

Kimenet a `results/` mappában: `results.md` (jelentés), `per_sample.csv` / `.jsonl` (dokumentumonként),
`classifier.csv`, `confusion_matrix.csv` / `.png`. Az újrafuttatás felülírja a mappát.

## Tesztek

```bash
python -m pytest -v
```

A nyelvi modellt igénylő tesztek kimaradnak, ha az Ollama nem fut.

## Beállítások

Minden beállítás a `config/config.yaml`-ban található (modellek, CLIP-leírások, OCR-nyelvek, küszöbök, ÁFA-kulcsok).

**Felhőalapú nyelvi modell.** Bármely OpenAI-kompatibilis végpont használható: `.env.example` → `.env`, majd
`LLM_BACKEND=api`, `LLM_API_KEY=…`, igény szerint `LLM_BASE_URL` és `LLM_MODEL`. A `.env` nem kerül a
verziókezelésbe.

## Saját adatok

Kép + azonos nevű `.json` a `data/own_receipts/` (nyugták), `data/invoices/` (számlák) vagy `data/negatives/`
(nem dokumentumok) mappában:

```json
{"doc_type": "receipt", "vendor": "KISBOLT KFT.", "date": "2026-11-28",
 "items": [{"name": "TEJ 2,8% 1L", "qty": 2, "price": 778}], "total": 778, "vat": 165}
```

A program csak a megadott mezőket értékeli. A `price` a sor teljes összege, a `date` `ÉÉÉÉ-HH-NN` formátumú. Ha a `text`
kulcs (a dokumentum teljes szövege) is meg van adva, a program a CER-t is kiszámolja. A `negatives` mappában a `.json` elhagyható.

## Könyvtárszerkezet

```
pipeline/   classify.py, ocr.py, llm.py, extract.py, validate.py, run.py, common.py
eval/       datasets.py, metrics.py, evaluate.py
app.py      Streamlit-felület
config/     config.yaml
scripts/    fetch_samples.py
data/       samples/, own_receipts/, invoices/, negatives/
results/    a kiértékelés jelentése és adatai
docs/       dokumentacio.md, hasznalat.md
tests/      pytest-tesztek
```
