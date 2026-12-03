# Nyugta- és számlafeldolgozó AI-lánc

## Összefoglaló

A projektben egy olyan rendszert készítettem, amely fényképezett vagy szkennelt nyugtákból és számlákból kinyeri az
eladó nevét, a dátumot, a tételeket, a végösszeget és az ÁFA összegét. A rendszer három előtanított modellt kapcsol
egymás után. A CLIP eldönti, hogy a kép nyugta, számla vagy egyéb, az EasyOCR felismeri a szöveget, a Qwen2.5 nyelvi
modell pedig a szövegből JSON formátumú adatokat állít elő. Az eredményt szabályok ellenőrzik, és ha hibát találnak, a
nyelvi modell egyszer újra megpróbálhatja a kinyerést. Modellt nem tanítottam: a feladatom a modellek összekapcsolása, az
eredmények ellenőrzése és a rendszer mérése volt.

A teszthalmaz 99 dokumentumának 53,5%-ánál a rendszer minden címkézett kulcsmezőt helyesen nyert ki, az ellenőrzés
pedig a hibás válaszok 90,9%-át jelezte. A telepítést és a futtatást a [hasznalat.md](hasznalat.md) írja le.

## 1. A feladat

A nyugták és számlák adatainak kézi rögzítése a könyvelésben és a költségelszámolásban lassú, és könnyű közben elírni
valamit. A feladat egyetlen modellel nem oldható meg: a képből előbb szöveget kell kinyerni, a szövegből mezőket, és
mivel mindkét lépés hibázhat, az eredményt ellenőrizni is kell.

A tervezésnél négy szempontot követtem. Minden modell külön lépésben fut, amely önállóan is elindítható, és a kimenetét
fájlba menti. A lépések egymás eredményére épülnek: a besorolás dönti el, hogy a feldolgozás folytatódik-e, és a
dokumentum típusa bekerül a nyelvi modell utasításába; a nyelvi modell az OCR szövegéből dolgozik; az ellenőrzés pedig
a nyelvi modell válaszát az OCR szövegével veti össze. A rendszernek fel kell ismernie a hibás eredményeket, és meg kell
kísérelnie kijavítani őket. Végül minden lépés minőségét nyilvános adatkészleteken mértem.

## 2. Felhasznált modellek és eszközök

### 2.1 CLIP

A dokumentumtípus besorolására az OpenAI CLIP modelljének ViT-B/32 változatát használom
(`openai/clip-vit-base-patch32`, Hugging Face Transformers). A CLIP a képeket és a szövegeket közös vektortérbe képezi,
ezért tanítás nélkül (zero-shot módon) is tud osztályozni: a képet ahhoz az osztályhoz sorolja, amelynek szöveges
leírásaihoz a leginkább hasonlít.

### 2.2 OpenCV és EasyOCR

A képek előfeldolgozását OpenCV-vel végzem, a szöveget az EasyOCR angol és magyar modellje ismeri fel. Az EasyOCR
minden felismert szóhoz befoglaló téglalapot és megbízhatósági értéket ad, ezeket a későbbi lépések is felhasználják.

### 2.3 Qwen2.5 7B

A mezők kinyerését a Qwen2.5 7B Instruct nyelvi modell végzi, amelyet helyben, Ollamával futtatok. A program
OpenAI-kompatibilis kliensen keresztül éri el a modellt, így a beállítások módosításával felhőalapú szolgáltatásra is
átállítható.

### 2.4 További eszközök

A program Python 3.10-ben készült. A JSON-válaszok szerkezetét pydantickal ellenőrzöm, a felület Streamlittel készült,
a kiértékeléshez pandast, scikit-learnt, matplotlibet és rapidfuzzt, a tesztekhez pytestet használtam. A fejlesztés
WSL2 alatt futó Ubuntun történt, egy 8 GB-os NVIDIA RTX 3050 videokártyával.

## 3. A rendszer felépítése

```mermaid
flowchart LR
    A[Kép] --> B["1. Besorolás<br/>CLIP"]
    B -- egyéb --> X[Leállás]
    B -- nyugta vagy számla --> C["2. Előfeldolgozás és OCR<br/>OpenCV, EasyOCR"]
    C --> D["3. Mezőkinyerés<br/>Qwen2.5 7B"]
    D --> E{"4. Ellenőrzés"}
    E -- rendben --> F[Eredmény]
    E -- hiba --> G["Újrapróbálkozás<br/>a hibaüzenetekkel"]
    G --> H{Ellenőrzés}
    H --> F
```

A feldolgozás négy lépésből áll. Az első lépésben (`pipeline/classify.py`) a CLIP eldönti, hogy a kép nyugta, számla
vagy egyéb. Ha egyéb, a feldolgozás leáll, különben a dokumentum típusa bekerül a nyelvi modell utasításába. A második
lépés (`pipeline/ocr.py`) előfeldolgozza a képet, felismeri a szöveget, és a szavakat sorokba rendezi. A harmadik
lépésben (`pipeline/extract.py`) a nyelvi modell a sorokba rendezett szövegből rögzített sémájú JSON-t állít elő. A
negyedik lépés (`pipeline/validate.py`) szabályokkal ellenőrzi a választ. Ha hibát talál, a nyelvi modell a
hibaüzenetekkel együtt még egyszer megkapja a feladatot, és a program a két válasz közül azt tartja meg, amelyikben
kevesebb a hiba.

A teljes láncot a `pipeline/run.py` futtatja. Minden lépés kimenetét külön fájlba menti az `outputs/<kép>/` mappába,
így bármelyik modell eredménye utólag is megvizsgálható. Az `app.py` Streamlit-felülete ugyanezt lépésenként, külön
füleken jeleníti meg.

## 4. Saját fejlesztés

### 4.1 Dokumentumtípus-besorolás

Az első mérésnél a CLIP szinte minden szkennelt dokumentumot, például a leveleket, a feljegyzéseket és az űrlapokat is
számlának sorolta. Ezt két változtatással javítottam. Az egy osztályhoz tartozó leírások beágyazásainak átlagolása
helyett minden leírás külön valószínűséget kap, és ezeket osztályonként összeadom. Emellett az „egyéb” osztályhoz 14
gyakori dokumentumtípus leírását vettem fel. A leírásokat a teszthalmaztól elkülönített fejlesztői részhalmazon
hangoltam (RVL-CDIP validation, CORD validation, SROIE train), ahol a pontosság 61%-ról 83%-ra nőtt. Az 5. fejezet
eredményei a teszt-részhalmazról származnak.

### 4.2 Előfeldolgozás és szövegfelismerés

A képet szürkeárnyalatossá alakítom, a hosszabbik oldalát legfeljebb 1600 képpontra méretezem, majd CLAHE-val
(kontrasztkorlátozott adaptív hisztogramkiegyenlítéssel) javítom a kontrasztot. Ezután megbecslem és kiegyenesítem a
kép ferdeségét. A becslés vetületi profilon alapul: a program a ±15°-os tartományban, előbb 1°-os, majd 0,1°-os
lépésekkel azt a szöget keresi, amelynél a szövegsorok a legélesebben elkülönülnek. Az első változat a nyugta mögötti
sötét asztalt is szövegnek tekintette, és fölöslegesen forgatott. Ezért adaptív küszöbölésre tértem át, és a program
csak akkor forgat, ha a profil élessége legalább másfélszeresére javul.

Az EasyOCR szavakat ad vissza, ezeket a téglalapok függőleges középpontja alapján sorokba rendezem. Ha egy soron belül
két szó között nagy a távolság, a program ` | ` jelet tesz közéjük. Erre az oszlopjelölésre a számláknál volt szükség:
nélküle egy `5 2 490 Ft 12 450 Ft` alakú sorból a nyelvi modell nem tudta megállapítani, melyik szám a mennyiség, az
egységár és a sorösszeg.

### 4.3 Mezőkinyerés

A nyelvi modell utasításának szabályait a fejlesztés közben előforduló hibák alapján fogalmaztam meg. A mennyiséget és
az egységárat tartalmazó sorok (például `2 db x 389 Ft` vagy `1X @11000`) nem önálló tételek, egy tételsor nem lehet az
eladó neve, számláknál pedig a bruttó végösszeget kell megadni. Az utasítás egy rövid mintapéldát is tartalmaz egy
pékségi nyugtáról, amely nem a tesztadatokból származik. A JSON-sémát kiegészítettem egy egységár mezővel
(`unit_price`), mert enélkül a modell gyakran az egységárat írta a sorösszeg helyére.

A válasz szerkezetét pydantic-modell ellenőrzi. Az összegeket saját függvény alakítja számmá, amely a magyar és a
nemzetközi számformátumokat egyaránt kezeli (`12 450 Ft`, `60,000`, `1 234,50`).

### 4.4 Ellenőrzés és önjavítás

Az ellenőrző szabályok egy része hibát jelez, és újrapróbálkozást vált ki. Ez történik, ha

- hiányzik a végösszeg vagy a tételek listája;
- a tételek összege sem a végösszeggel, sem a végösszeg és az ÁFA különbségével (nettó számla), sem a nyomtatott
  részösszeggel nem egyezik;
- egy tételnél a mennyiség és az egységár szorzata eltér a sorösszegtől, vagy egy mennyiségsor tételként szerepel;
- az ÁFA nem esik 0 és a végösszeg közé, vagy a belőle számolt kulcs nem hihető;
- a dátum érvénytelen, 2000 előtti vagy jövőbeli;
- a végösszeg vagy a dátum nem található meg az OCR-szövegben, vagyis a modell valószínűleg kitalálta;
- a kinyert összeg ezerszerese szerepel a szövegben, ami az ezres elválasztó félreolvasására utal (`31.000` helyett
  31).

A többi szabály csak figyelmeztet: ilyen a hiányzó dátum, a vegyes ÁFA-kulcs, és az, ha egy mező értéke 0,5 alatti
OCR-megbízhatóságú szövegből származik. Az összegeket a program tűréssel keresi az OCR-szövegben, mert az EasyOCR
gyakran félreolvassa vagy szétválasztja őket. Így a `63 ooo` 63000-nek, a `66 15` pedig 66,15-nek számít.

Újrapróbálkozáskor a modell megkapja a hibaüzeneteket. Ahol lehet, a program általános tanács helyett konkrét tippet ad,
például jelzi, hogy a többlet összege megegyezik egy tétel árával, tehát az valószínűleg mennyiségsor, vagy megnevezi azt
az OCR-sort, amelyen a hiányzó összeg szerepel.

Két hiba miatt kellett szigorítanom az újrapróbálkozás szabályain. Előfordult, hogy a modell egy összegeltérést úgy
„javított”, hogy a végösszeget átírta a tételek összegére. Ezért hibának számít, ha a végösszeg nem szerepel az
OCR-szövegben, és azonos hibaszámnál az első válasz marad. Az első teljes mérésnél a modell a hibásnak jelzett dátumot
egyszerűen törölte, és a rendszer ezt javításként fogadta el. Azóta egy korábban kitöltött mező törlése is hibának
számít, és az utasítás kifejezetten tiltja a törlést. Ezután az újrapróbálkozás egyetlen helyes választ sem rontott el,
korábban hármat igen.

### 4.5 Kiértékelő keretrendszer

Az `eval/` mappában adatbetöltők (CORD v2, SROIE, RVL-CDIP és saját mappák), metrikák (karakterhiba-arány, normalizált
mezőegyezés, tételszintű F1) és egy futtatóprogram található. A futtató minden dokumentumnál elmenti az első és a
javított választ is, így egyetlen futásból összevethető a rendszer önjavítással és anélkül.

## 5. Tesztelés és eredmények

### 5.1 Egységtesztek

A projektben 73 pytest-teszt van. Ezek lefedik a számformátumok értelmezését, a JSON-válaszok feldolgozását, az összes
ellenőrző szabályt, az újrapróbálkozás logikáját (egy álmodellel), a metrikákat és az adatbetöltőket. Néhány teszt a
valódi modellekkel fut (besorolás, OCR, nyelvi modell, teljes lánc); a nyelvi modellt igénylők kimaradnak, ha az Ollama
nem fut.

### 5.2 Adatok

A kiértékeléshez nyilvános adatkészletek teszt-részhalmazait használtam:

- CORD v2: 47 indonéz nyugta, címkézett tételekkel, végösszeggel és ÁFÁ-val;
- SROIE: 50 malajziai nyugta, címkézett eladóval, dátummal és végösszeggel;
- RVL-CDIP: 25 számla és 45 egyéb dokumentum (levelek, űrlapok, feljegyzések), csak a besoroláshoz;
- két szintetikus magyar dokumentum, egy nyugta és egy számla.

A teljes jelentés a [`results/results.md`](../results/results.md), a dokumentumonkénti eredmények a
`results/per_sample.csv` fájlban találhatók.

### 5.3 Eredmények

A besorolás 123 képen 80,5%-os pontosságot ért el. Az osztályonkénti F1-érték nyugtánál 91,5%, számlánál 67,6%,
egyéb dokumentumoknál 79,0%. Annak eldöntése, hogy a kép dokumentum-e, vagyis hogy a lánc helyesen folytatódik vagy
áll-e le, 86,2%-ban volt helyes. A tévesztési mátrix az 1. ábrán látható.

![1. ábra: a besorolás tévesztési mátrixa](../results/confusion_matrix.png)

*1. ábra: a besorolás tévesztési mátrixa*

Az OCR karakterhiba-aránya (CER) a CORD-on 20,2%, a SROIE-n 18,2%.

Az 1. táblázat a mezőkinyerés eredményét mutatja önjavítás nélkül és önjavítással. A SROIE-n a dátum 82,0%-ban, a
végösszeg 78,0%-ban volt helyes, az eladó neve normalizált egyezéssel 50,0%-ban, szöveghasonlóság alapján 78,1%-ban.

*1. táblázat: helyesen kinyert mezők aránya*

| Mérés | Önjavítás nélkül | Önjavítással |
|---|---|---|
| CORD, végösszeg | 70,2% | 76,6% |
| CORD, tételek | 34,0% | 44,7% |
| Minden címkézett kulcsmező helyes (99 dokumentum) | 49,5% | 53,5% |

Az ellenőrzés a CORD-on a hibás válaszok 90,9%-át jelezte, a helyes válaszok 7,1%-ánál adott téves riasztást. Az
újrapróbálkozás 43 hibás válaszból 4-et javított ki, helyes választ nem rontott el. Egy dokumentum feldolgozása
átlagosan körülbelül 12 másodpercig tart, ebből az OCR 0,75, a mezőkinyerés 6,5 másodperc.

### 5.4 Az előfeldolgozás hatása

Az előfeldolgozás hatását 39 képen mértem. A CLAHE a CER-t a CORD-on 27,7%-ról 23,1%-ra, a SROIE-n 19,9%-ról
19,0%-ra csökkentette. A ferdeségjavítás ezeken a többnyire egyenes képeken nem segít, a CORD-on kissé ront is, részben
azért, mert a forgatás megváltoztatja a sorok csoportosítását. A 3°-kal elforgatott szintetikus nyugtánál viszont
szükség van rá, ezért alapértelmezetten bekapcsoltam, és a `--no-deskew` kapcsolóval kikapcsolható.

### 5.5 Az első és a végleges mérés

Az első teljes futás eredménye a [`results/results_run1.md`](../results/results_run1.md) fájlban található. Ebben az
újrapróbálkozás 3 helyes választ rontott el, és a SROIE-n a teljesen helyes dokumentumok arányát 66%-ról 60%-ra
csökkentette. A 4.4. pontban leírt módosítások után nem rontott el helyes választ, és a SROIE-eredmény sem csökkent.

## 6. Korlátok

A rendszer legnagyobb korlátja az OCR. A kis felbontású, vízjeles vagy gyűrött nyugtákon az EasyOCR számjegyeket
hagy ki (például `64,500` helyett `500`-at olvas), ezt pedig a későbbi lépések nem tudják pótolni. Ez az oka annak is,
hogy az újrapróbálkozás a 43 hibás válaszból csak 4-et javított ki.

Az EasyOCR magyar modellje az ő-t és az ű-t gyakran ó-nak és ú-nak olvassa (`Tűzőgép` helyett `Túzógép`). A nyelvi
modell ezt sokszor kijavítja.

A 7B paraméteres nyelvi modell újrapróbálkozáskor gyakran megismétli az előző válaszát, és csak konkrét tippek hatására
változtat rajta.

A CLIP a dokumentumszerű képeket, például az űrlapokat és a költségvetési táblázatokat gyakran számlának látja, ezért a
számla osztály precizitása (precision) csak 53%. A nyugta és a számla összetévesztése azonban csak a nyelvi modell
utasítását befolyásolja, a láncot nem állítja le.

A SROIE csak a dátumot és a végösszeget címkézi, ezért ott a tételekre vonatkozó jogos hibajelzések is téves riasztásnak
számítanak (54,5%). Az ellenőrzés minőségét ezért a CORD-on mért értékek mutatják megbízhatóbban.

Kevés valódi magyar adatom volt: a magyar teszt két szintetikus dokumentumból áll. Saját fényképezett nyugtákat a
`data/own_receipts/` mappába lehet tenni, a kiértékelés ezeket automatikusan felhasználja.

A tesztadatok egy része a fejlesztést is befolyásolta, mert az első mérés hibáinak elemzése után módosítottam az
ellenőrzésen. A módosításokat a fejlesztői részhalmazon is ellenőriztem, de a végleges számok így kissé optimisták
lehetnek.

Végül a CLIP-nél az osztályonkénti valószínűség-összegzés kissé előnyben részesíti azt az osztályt, amelyhez több leírás
tartozik.

## 7. Források

### Modellek

1. Radford, A. et al. (2021): Learning Transferable Visual Models From Natural Language Supervision. A CLIP ViT-B/32
   modell: `openai/clip-vit-base-patch32` (MIT-licenc).
2. JaidedAI: EasyOCR. https://github.com/JaidedAI/EasyOCR (Apache-2.0).
3. Qwen Team, Alibaba Cloud (2024): Qwen2.5-7B-Instruct, Ollamán keresztül (Apache-2.0).

### Adatkészletek

4. Park, S. et al. (2019): CORD: A Consolidated Receipt Dataset for Post-OCR Parsing. `naver-clova-ix/cord-v2`
   (CC BY 4.0).
5. ICDAR 2019 Robust Reading Challenge on Scanned Receipts OCR and Information Extraction (SROIE).
   `jsdnrs/ICDAR2019-SROIE`.
6. Harley, A. W. et al. (2015): Evaluation of Deep Convolutional Nets for Document Image Classification and Retrieval.
   Az osztályonként 100 képet tartalmazó változat: `jordyvl/rvl_cdip_100_examples_per_class`.
7. Az „egyéb” osztály két fényképe a scikit-learn beépített mintaképei közül való (`load_sample_images`).

### Könyvtárak

PyTorch, Hugging Face Transformers és Datasets, OpenCV, Ollama, OpenAI Python SDK, pydantic, Streamlit, pandas,
scikit-learn, matplotlib, rapidfuzz, python-dateutil, PyYAML, python-dotenv, pytest.

Külső kódot nem vettem át. A lánc, az ellenőrzés és a kiértékelés a fenti könyvtárakra épülő saját fejlesztés.
