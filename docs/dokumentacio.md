# Nyugta- és számlafeldolgozó AI-lánc – projektdokumentáció

Három előtanított AI-modellt összekapcsoló rendszer, amely egy fényképezett vagy szkennelt nyugtáról / számláról
strukturált adatokat állít elő (eladó, dátum, tételek, végösszeg, ÁFA), majd szabályokkal ellenőrzi az eredményt, és
hiba esetén a nyelvi modellt egyszer önjavításra kéri. Modelltanítás nincs, a hangsúly a modellek összekapcsolásán, az
ellenőrzésen és a mérésen van.

## 1. A probléma és a projekt célja

Nyugták és számlák kézi feldolgozása (könyvelés, költségelszámolás) lassú és hibaérzékeny. Egyetlen modell nem oldja meg
a feladatot: a képből előbb szöveget kell kinyerni, a szövegből mezőket, és mivel minden lépés hibázhat, az eredményt
ellenőrizni kell.

A projekt célja egy olyan feldolgozási lánc, amelyben

- minden modell külön, önállóan is futtatható és ellenőrizhető lépést végez,
- egy lépés eredménye a következő bemenete (a besorolás dönt a folytatásról és a promptról, az OCR szövegéből dolgozik
  a nyelvi modell, az ellenőrzés az OCR-t és a nyelvi modell válaszát is felhasználja),
- a hibás eredményeket a rendszer felismeri, és megpróbálja kijavítani,
- minden lépés minősége számszerűen mérhető.

## 2. Felhasznált modellek, eszközök, technológiák

| Lépés | Modell / eszköz | Feladata |
|---|---|---|
| 1. Besorolás | **CLIP** `openai/clip-vit-base-patch32` (Hugging Face Transformers) | zero-shot: nyugta / számla / egyéb; „egyéb” esetén a lánc leáll |
| 2. Szövegfelismerés | **OpenCV** előfeldolgozás + **EasyOCR** (angol + magyar) | szövegsorok dobozokkal és megbízhatósággal |
| 3. Mezőkinyerés | **Qwen2.5 7B** (`qwen2.5:7b`) **Ollama**-n futtatva, helyben | az OCR-szövegből szigorú JSON: eladó, dátum, tételek, végösszeg, ÁFA |
| 4. Ellenőrzés | saját szabályrendszer (Python) + a 3. lépés modellje újrapróbálkozásra | összegek, dátum, ÁFA, OCR-egyezés ellenőrzése, önjavítás |

Egyéb: Python 3.10, PyTorch, pydantic (JSON-séma), OpenAI-kompatibilis kliens (Ollama és felhőalapú API között
konfigurációval váltható), Streamlit (felület), pandas / scikit-learn / matplotlib (kiértékelés), rapidfuzz (CER),
pytest. Fejlesztői környezet: WSL2 Ubuntu, NVIDIA RTX 3050 (8 GB).

## 3. A rendszer felépítése

```mermaid
flowchart LR
    A[Kép] --> B["1. CLIP<br/>nyugta / számla / egyéb"]
    B -- egyéb --> X[Leállás]
    B -- nyugta / számla --> C["2. OpenCV + EasyOCR<br/>szürkeárnyalat, CLAHE,<br/>ferdeségjavítás, OCR"]
    C --> D["3. Qwen2.5 7B<br/>JSON-kinyerés"]
    D --> E{"4. Ellenőrzés"}
    E -- rendben --> F[Eredmény]
    E -- hiba --> G["Újrapróbálkozás<br/>a hibaüzenetekkel"]
    G --> H{Ellenőrzés}
    H --> F
```

1. **Besorolás** (`pipeline/classify.py`). A CLIP a képet és osztályonként több szöveges leírást („a printed cash
   register receipt”, „a scanned business letter” …) közös térbe képez. Minden leírás külön valószínűséget kap, egy
   osztály valószínűsége a hozzá tartozó leírásoké együtt. „Egyéb” esetén a lánc leáll, a „nyugta”/„számla” címke a
   3. lépés promptjába kerül.
2. **OCR** (`pipeline/ocr.py`). Szürkeárnyalat, átméretezés, CLAHE kontrasztjavítás, ferdeségbecslés és forgatás, majd
   EasyOCR. A felismert szavakat a program sorokba rendezi, a sorokon belüli nagy oszlopközöket ` | ` jellel jelöli.
3. **Kinyerés** (`pipeline/extract.py`, `pipeline/llm.py`). A nyelvi modell a sorokba rendezett OCR-szövegből
   rögzített JSON-sémájú választ ad (strukturált kimenet). A válasz feldolgozása kezeli a magyar és nemzetközi
   számformátumokat (`12 450 Ft`, `60,000`, `1 234,50`).
4. **Ellenőrzés és önjavítás** (`pipeline/validate.py`). Szabályok vizsgálják a választ. Hiba esetén a modell egyszer
   újra próbálkozhat, megkapva a hibaüzeneteket és konkrét tippeket. A rendszer rögzíti, hogy a javítás sikerült-e, és a
   jobb választ használja.

A `pipeline/run.py` a teljes láncot futtatja, és minden lépés kimenetét külön fájlba menti (`outputs/<kép>/`), így
minden modell eredménye külön is megvizsgálható. Az `app.py` Streamlit-felület ugyanezt lépésenként, füleken mutatja.

## 4. Megvalósítás, saját fejlesztés

**Besorolás.** Az első mérésen a CLIP szinte minden szkennelt dokumentumot (levél, feljegyzés, űrlap) számlának
sorolt. Két változtatás segített: (1) minden leírás külön valószínűséget kap, és ezeket osztályonként összeadom,
ahelyett, hogy a leírások beágyazásait átlagolnám; (2) az „egyéb” osztály 14 tipikus dokumentumtípus leírását kapta meg.
A promptokat **külön fejlesztői adatrészen** hangoltam (RVL-CDIP validation, CORD validation, SROIE train), ott a
pontosság 61%-ról 83%-ra nőtt. A közölt számok a teszt-részhalmazról származnak.

**OCR-előfeldolgozás.** A ferdeségbecslés vetületi profilon alapul: azt a szöget keresi (±15°, előbb 1°-os, majd
0,1°-os lépésekkel), ahol a szövegsorok a legélesebben elkülönülnek. Az első változat a nyugta mögötti sötét asztalt
szövegnek nézte, és fölöslegesen forgatott, ezért adaptív küszöbölést használok, és a program csak akkor forgat, ha a
javulás egyértelmű. A sorokba rendezés a dobozok függőleges középpontján alapul. Az oszlopközök jelölése (` | `)
nélkül az `5 2 490 Ft 12 450 Ft` jellegű számlasorok a nyelvi modell számára is értelmezhetetlenek voltak.

**Kinyerés.** A prompt szabályai a tipikus hibákból születtek: mennyiségsorok („2 db x 389 Ft”, „1X @11000”) nem
külön tételek, a tételsor nem eladó, számláknál a bruttó végösszeg kell. Egy rövid, a tesztadatoktól eltérő példa
(pékségi nyugta) is a promptba került. A sémát `unit_price` mezővel bővítettem, mert enélkül a modell az egységárat
írta a sorösszeg helyére.

**Ellenőrzési szabályok.** Hibának számít (újrapróbálkozást vált ki):

- a tételek összege nem egyezik a végösszeggel, a végösszeg mínusz ÁFÁ-val (nettó számla) vagy a nyomtatott
  részösszeggel;
- mennyiség × egységár ≠ sorösszeg; mennyiségsor tételként szerepel;
- az ÁFA nem 0 és a végösszeg közé esik, vagy implikált kulcsa nem hihető;
- a dátum nem érvényes, 2000 előtti vagy jövőbeli;
- a végösszeg vagy a dátum nem található meg az OCR-szövegben (a modell kitalálta);
- az érték ezerszerese szerepel a szövegben (`31.000` → 31 tévesen, ezres elválasztó).

Figyelmeztetés (újrapróbálkozás nélkül): hiányzó dátum, vegyes ÁFA-kulcs és az, ha egy mező értéke 0,5 alatti
OCR-megbízhatóságú szövegből származik. Az OCR-szövegben a program tűréssel keresi az összegeket (`63 ooo` → 63000,
`66 15` → 66.15, több szóra tört összegek).

**Önjavítás.** A hibaüzenetek általános tanácsok helyett konkrétak: „a többlet 11000 megegyezik az *IX* tétel árával,
valószínűleg mennyiségsor” vagy „a hiányzó összeg ezen a soron szerepel: …”. Tanulságok a fejlesztésből:

- a modell egy összegeltérést a végösszeg átírásával „javított”, ezért a nem az OCR-ből származó végösszeg hiba,
  döntetlennél pedig az első válasz marad;
- az első teljes mérésen a modell a hibás dátumot törléssel „javította”, és a rendszer ezt elfogadta. Javítás: egy
  korábban kitöltött mező törlése hibának számít, a prompt pedig tiltja a törlést. Ezzel a rontások száma 3-ról 0-ra
  csökkent.

**Kiértékelő keretrendszer** (`eval/`). Adatbetöltők (CORD v2, SROIE, RVL-CDIP, saját mappák), metrikák (CER,
normalizált mezőegyezés, tétel-F1) és egy futtató, amely minden dokumentumra rögzíti az első és a javított választ,
így az „ellenőrzés + újrapróbálkozás nélkül / vele” összehasonlítás egyetlen futásból adódik.

## 5. Tesztelés és eredmények

**Egységtesztek.** 73 pytest-teszt: számformátumok, JSON-feldolgozás, minden ellenőrzési szabály, az újrapróbálkozás
logikája (álmodellel), metrikák, adatbetöltők, valamint valódi modellekkel futó tesztek (osztályozó, OCR, Ollama,
teljes lánc). A nyelvi modellt igénylő tesztek kimaradnak, ha az Ollama nem fut.

**Kiértékelés** (`python -m eval.evaluate`). Adatok a teszt-részhalmazokból: 47 CORD (indonéz nyugták: tételek,
végösszeg, ÁFA címkézve), 50 SROIE (malajziai nyugták: eladó, dátum, végösszeg), 2 szintetikus magyar dokumentum, a
besoroláshoz továbbá 25 RVL-CDIP számla és 45 egyéb dokumentum (levél, űrlap, feljegyzés …). Teljes jelentés:
[`results/results.md`](../results/results.md), dokumentumonkénti adatok: `results/per_sample.csv`.

| Mérés | Eredmény |
|---|---|
| Besorolás pontossága (123 kép) | **80,5%** (nyugta F1 91,5%, számla 67,6%, egyéb 79,0%) |
| Dokumentum / nem dokumentum döntés (a lánc leállása) | **86,2%** |
| OCR karakterhiba-arány (CER), CORD / SROIE | **20,2%** / **18,2%** |
| CORD végösszeg / tételek helyesen, újrapróbálkozás nélkül → vele | 70,2% → **76,6%** / 34,0% → **44,7%** |
| SROIE dátum / végösszeg / eladó (normalizált egyezés) | **82,0%** / **78,0%** / 50,0% (hasonlóság alapján 78,1%) |
| Ellenőrzés: hibás válaszok kiszűrése (CORD) | **90,9%**, téves riasztás 7,1% |
| Újrapróbálkozás: hibás → helyes / helyes → hibás | **4 / 43** / **0** |
| Minden címkézett kulcsmező helyes (99 dokumentum) | 49,5% → **53,5%** |
| Átlagos feldolgozási idő dokumentumonként | ~12 s (OCR 0,75 s, nyelvi modell 6,5 s) |

![Tévesztési mátrix](../results/confusion_matrix.png)

**Előfeldolgozás hatása (39 kép, CER).** CLAHE nélkül → vele: CORD 27,7% → 23,1%, SROIE 19,9% → 19,0%. A
ferdeségjavítás ezeken a többnyire egyenes képeken nem javít (CORD-on kissé ront, részben mert a forgatás megváltoztatja
a sorok csoportosítását), a 3°-kal elforgatott szintetikus nyugtán viszont szükséges, ezért alapból bekapcsolt, és
`--no-deskew` kapcsolóval kikapcsolható.

**Az első és a végleges mérés** ([`results/results_run1.md`](../results/results_run1.md)). Az első teljes futásban az
újrapróbálkozás 3 helyes választ rontott el, és a SROIE-n 66%-ról 60%-ra csökkentette a helyes dokumentumokat. A 4.
pontban leírt javítás után a rontás 0, a SROIE-eredmény nem csökken.

## 6. Korlátok és tapasztalt hibák

- **Az OCR a fő szűk keresztmetszet.** A kis felbontású, vízjeles vagy gyűrött nyugtákon az EasyOCR számjegyeket
  veszít (`64,500` helyett `500`), ezt utólag egyik modell sem tudja pótolni. Ezért javít keveset az újrapróbálkozás
  (4/43).
- **Az EasyOCR magyar modellje az ő-t és az ű-t gyakran ó-nak és ú-nak olvassa** (`Tűzőgép` → `Túzógép`). A nyelvi modell ezt
  sokszor korrigálja.
- **A 7B-s nyelvi modell gyakran megismétli előző válaszát** az újrapróbálkozáskor, csak konkrét tippekre változtat.
- **A CLIP a dokumentumszerű képeket (űrlap, költségvetési táblázat) gyakran számlának látja.** A számla osztály
  precizitása (precision) 53%. A nyugta / számla tévesztés csak a promptot befolyásolja, a láncot nem állítja le.
- **A SROIE csak dátumot és végösszeget címkéz**, ezért ott a tételhibákra vonatkozó jogos jelzések is téves
  riasztásnak számítanak (54,5%). A CORD a megbízhatóbb mérce.
- **Kevés valódi magyar adat.** A magyar teszt két szintetikus dokumentum. Saját fényképezett nyugták a
  `data/own_receipts/` mappába tehetők, és a kiértékelés automatikusan felhasználja őket.
- **A tesztadat egy része a fejlesztést is befolyásolta.** Az első mérés hibáinak elemzése után módosítottam az
  ellenőrzésen. A javításokat a fejlesztői adatrészen is ellenőriztem, de a végleges számok így kissé optimisták lehetnek.
- A CLIP osztályonkénti valószínűség-összegzése a több leírással rendelkező osztályt kissé előnyben részesíti.

A telepítés és a futtatás leírása: [hasznalat.md](hasznalat.md).

## 7. Források

**Modellek**

- CLIP ViT-B/32 – Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, 2021;
  `openai/clip-vit-base-patch32` (MIT)
- EasyOCR – JaidedAI, https://github.com/JaidedAI/EasyOCR (Apache-2.0)
- Qwen2.5-7B-Instruct – Qwen Team, Alibaba Cloud, 2024, Ollama-n keresztül (Apache-2.0)

**Adatkészletek**

- CORD v2 – Park et al., *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*, 2019;
  `naver-clova-ix/cord-v2` (CC BY 4.0)
- SROIE – ICDAR 2019 Robust Reading Challenge on Scanned Receipts OCR and Information Extraction;
  `jsdnrs/ICDAR2019-SROIE`
- RVL-CDIP – Harley et al., *Evaluation of Deep Convolutional Nets for Document Image Classification and Retrieval*,
  2015; 100 kép/osztály változat: `jordyvl/rvl_cdip_100_examples_per_class`
- Az „egyéb” osztály két fényképe a scikit-learn beépített mintaképei közül való (`load_sample_images`)

**Könyvtárak, eszközök:** PyTorch, Hugging Face Transformers és Datasets, OpenCV, Ollama, OpenAI Python SDK, pydantic,
Streamlit, pandas, scikit-learn, matplotlib, rapidfuzz, python-dateutil, PyYAML, python-dotenv, pytest.

Külső kódot nem vettem át: a lánc, az ellenőrzés és a kiértékelés saját fejlesztés a fenti könyvtárak használatával.
