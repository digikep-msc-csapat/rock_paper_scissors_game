

# Kő papír olló játék

## Részfeladatok (komponensek)

### 1. Webcam stream feldolgozás + mozgás érzékelés

Bemenet: webcam stream  
Kimenet: egy kép a két kézről amikor megálltak  
  
Webcam streamből másodpercenként x db kép kiolvasása (FPS).  
Utolsó n db képre az egymást követő képek közötti különbség kiszámítása.  
Ez összesen n-1 db különbség lesz: d12, d23, d34, ..., dn-1n.  
Vesszük a különbségek átlagát: (d12 + d23 + d34 + ... + dn-1n) / (n-1).  
Ha ez az érték egy threshold felett van, akkor úgy vesszük h mozognak a kezek, ha pedig alatta, akkor úgy vesszük h megálltak a kezek.  
Ha megálltak a kezek, akkor a képet továbbküldjük a kövi komponensnek szegmentálásra.  

Legyen setter metódusa az alábbi paraméterekre:
* FPS
* N (utolsó N db képet nézi)
* különbségkép határérték
  
(Két kép közti különbség kiszámítása: pixelenkénti különbségnégyzeteket szummázzuk.)  

### 2. Kezek szegmentálása + szétválasztás két külön képre

Bemenet: egy kép a két kézről  
Kimenet: két kép 1-1 kézről VAGY hibaüzenet ha nem sikerült a szétválasztás
  
Kép konvertálása HSV színtérbe.  
A két kéz szín szerinti szegmentálása: az alsó és felső intervallum közé eső pixelértékeket kézpontoknak vesszük, a többit háttérpontnak -> így egy fekete-fehér maszkot kapunk.  
Morfológiai szűrés a maszkon: erózió, dilattáció, dilattáció, erózió.  
Az így kapott maszkon a komponensek meghatározása valamilyen opencv függvénnyel -> a két legnagyobb komponenst vesszük úgy h ezek a kezek.  
Bal és jobb oldali kéz meghatározása: vesszük a kéz komponensek tömegközéppontjának x koordinátáját, amelyik balrább van az a bal oldali.  
  
Vesszük az egyik kéz befoglaló téglalapját.  
Hozzáveszünk még kb 20 pixelnyi "margót" mind a 4 oldalról, hogy hagyjunk egy kis helyet a kéz és az új kép széle között.  
Az így kapott téglalapot további pixelek bevételével kiegészítjük négyzetté pl. ha a téglalap x magas és y széles, x < y, akkor (y-x)/2 pixelt hozzáadunk alulról és felülről is, így egy y*y méretű négyzetet jelöltünk ki.  
Ezt a négyzetet kivágjuk az eredeti képből -> ez a kép így már csak 1 kezet tartalmaz.  
Ugyanezt megcsináljuk a másik kézre is.  

Legyen setter metódusa az alábbi paraméterekre:
* alsó határérték
* felső határérték

(Azért kell négyzetté kiegészíteni, mert a CNN négyzet alakú input képet vár.)  

### 3. Kéz osztályozása betanított CNN segítségével

Bemenet: egy kép egy kézről  
Kimenet: egy osztálycímke (kő/papír/olló) VAGY hibaüzenet ha nem sikerült felismerni  

BSc-s mélytanulás projektmunkán házszámok, állatok, járművek felismerésére kellett CNN-t tanítanom, felraktam ennek a jupyter notebookját docs mappába, sztem az kiindulási alapnak nem rossz.  

Ami most extra:  
* Lesz egy threshold a felismerés megbízhatóságára. Ha a softmax rétegben a legnagyobb valószínűség kisebb mint ez a threshold, akkor úgy kell venni h nem ismerhető fel a kéz által mutatott szimbólum.  
* Sztem a CNN nem lesz akkora h ne futna el lokálisan is egy laptopon (8 GB RAM, integrált GPU), de azért better safe than sorry nézzük meg h lokálban is működik-e (ha pl. google colab-ben volt alapból elkészítve).
* Az input kép mérete nincs fixálva, csak annyit tudunk róla h négyzet alakú, ezért vagy AdaptiveAvgPool2d réteg kell az utolsó konvolúciós réteg és a fully connected réteg közé, vagy csak simán át kell méretezni az input képet valamilyen opencv függvénnyel és akkor a CNN mindig fix méretű inputot kap.

Legyen setter metódusa az alábbi paraméterre:
* konfidencia határérték

### 4. Kéz osztályozása MediaPipe Hands segítségével

Bemenet: egy kép egy kézről  
Kimenet: egy osztálycímke (kő/papír/olló) VAGY hibaüzenet ha nem sikerült felismerni  

Legyen setter metódusa az alábbi paraméterre:
* konfidencia határérték

### 5. GUI + játékmenet vezérlés

Képernyőtervhez (docs mappában van) hasonló GUI app.  
Paraméter beállításokat (lásd képernyőterv) és a játékmenetet kell kezelnie.  
Ehhez kommunikálnia kell az előző 4 komponenssel is:
* Játék indítása után webcam stream feldolgozó komponenstől bekéri a képet a két kézről
* Ezt továbbítja a kezeket szegmentáló és szétválasztó komponensnek, ami majd két képet ad vissza (egyik a bal, másik a jobb játékosé)
* Továbbítja a képeket az osztályozónak (ami vagy a CNN vagy a MediaPipe Hands, ezt lehet majd cserélgetni), ami visszaad egy-egy osztálycímkét
* Ha sikeres volt az osztálycímkék meghatározása, akkor megállapítja h ki nyert (vagy döntetlen volt) és növeli a nyertes pontszámát
  
Ha a felhasználó vmilyen paramétert (pl. FPS, különbségkép határérték, kéz szegmentáláshoz alsó és felső határérték, CNN/MediaPipe Hands konfidencia határértéke) módosít, akkor a megfelelő komponensnek hívja meg a setter metódusát.


## Telepítés

```bash
cd rock_paper_scissors_game
python3.12 -m venv src/venv
source src/venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

