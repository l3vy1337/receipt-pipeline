# Telepítés és használat

## Követelmények

Linux vagy WSL2 és Python 3.10 vagy újabb. NVIDIA GPU ajánlott, de a program CPU-n is fut, csak lassabban.

## Telepítés

```bash
scripts/setup.sh
```

A szkript létrehozza a `.venv` környezetet, telepíti a csomagokat, a `.env.example` alapján elkészíti a `.env` fájlt,
telepíti és elindítja az Ollamát, ha még nincs a gépen, letölti a nyelvi modellt (kb. 4,7 GB), a CLIP és az EasyOCR
modelljeit, végül előállítja a mintaképeket. Biztonságosan újrafuttatható, a meglévő környezetet és `.env` fájlt nem írja felül. A
`--test` kapcsolóval a végén a teszteket is lefuttatja, a `--yes` kapcsolóval nem kérdez, a
`--skip-models` kapcsolóval pedig kihagyja a modellek letöltését.

Ha valamelyik rendszercsomag hiányzik, a szkript kiírja a telepítéséhez szükséges parancsot. A teszt-adatkészletek a
kiértékelés első futtatásakor töltődnek le.

A telepítés után minden parancs a projekt gyökeréből, aktivált környezettel futtatandó:

```bash
source .venv/bin/activate
```

## A teljes lánc

```bash
python -m pipeline.run data/samples/*.png data/samples/*.jpg
python -m pipeline.run kep.jpg --no-retry --no-clahe --no-deskew   # egyes részek kikapcsolása az összehasonlításhoz
```

Minden képhez létrejön egy `outputs/<kép>/` mappa:

| Fájl | Tartalom |
|---|---|
| `00_input.*` | az eredeti kép másolata |
| `01_classify.json` | a dokumentumtípus és az osztályok valószínűsége |
| `02_ocr.json` | a felismert sorok és szavak a helyükkel és a megbízhatóságukkal |
| `02_ocr.txt` | a felismert szöveg |
| `02_preprocessed.png` | az előfeldolgozott kép |
| `02_overlay.png` | a felismert szavak téglalapjai a képen, a bizonytalanok pirossal |
| `03_extract.json` | a nyelvi modell első válasza |
| `04_validate.json` | a talált hibák és az újrapróbálkozás eredménye |
| `05_result.json` | az állapot, a végleges adatok, a figyelmeztetések és a futásidők |

Az állapot `ok`, `warnings`, `invalid`, `not_a_document` vagy `error` lehet.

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
python -m eval.evaluate --limit 50 --cls-per-class 50 --ocr-ablation 20   # kb. 25 perc
python -m eval.evaluate --resume                                          # megszakadt futás folytatása
python -m eval.evaluate --skip-classifier --datasets own --limit 100      # csak a saját nyugták kiértékelése
```

Az eredmények a `results/` mappába kerülnek: a jelentés a `results.md`, a dokumentumonkénti adatok a
`per_sample.csv` és a `per_sample.jsonl`, a besorolás eredményei a `classifier.csv` és a `confusion_matrix` fájlok.
Az újrafuttatás felülírja a mappa tartalmát.

## Tesztek

```bash
python -m pytest -v
```

A nyelvi modellt igénylő tesztek kimaradnak, ha az Ollama nem fut.

## Beállítások

Minden beállítás a `config/config.yaml`-ban található (modellek, CLIP-leírások, OCR-nyelvek, küszöbök, ÁFA-kulcsok).

Felhőalapú nyelvi modellhez bármely OpenAI-kompatibilis végpont használható. Ehhez a `.env` fájlban be kell állítani
az `LLM_BACKEND=api` és az `LLM_API_KEY` értékét, szükség esetén az `LLM_BASE_URL`-t és az `LLM_MODEL`-t is. Ha ez a
telepítés előtt megtörténik, a `scripts/setup.sh` kihagyja az Ollamát. A `.env` fájl nem kerül verziókezelésbe.

## Saját adatok

Saját képeket a `data/own_receipts/` (nyugták), a `data/invoices/` (számlák) vagy a `data/negatives/`
(nem dokumentumok) mappába lehet tenni, mindegyik mellé egy azonos nevű `.json` fájllal:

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
scripts/    setup.sh, fetch_samples.py
data/       samples/, own_receipts/, invoices/, negatives/
results/    a kiértékelés jelentése és adatai
docs/       dokumentacio.md, hasznalat.md
tests/      pytest-tesztek
```
