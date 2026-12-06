

# Kő papír olló játék


## Telepítés

```bash
cd rock_paper_scissors_game/src
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Alkalmazás elindítása

```bash
python3 gui.py
```

## Használati utasítás

A felhasználói felületen a webkamera videófolyama (current_frame) mellett megjelenik az utolsó megálláskor rögzített kép (stable_frame) is. A megálláskor rögzített képen CNN osztályozó esetén a szín szerinti szegmentáló által meghatározott befoglaló négyzetek, MediaPipe osztályozó esetén pedig az általa meghatározott vázkijelölés és befoglaló téglalap is látható.  

A felhasználói felületen legördülő listából kiválasztható az osztályozó: CNN vagy MediaPipe.  
CNN osztályozó használata esetén megadható egy minimum valószínűségi küszöbérték is (0-1 közötti szám), ha a CNN ettől kevésbé bizonyos az osztálycímkében, akkor a legvalószínűbb osztálycímke helyett "?" jelenik meg.  
Lehetőségünk van megadni a mozgásérzékelő komponens három paraméterét: FPS (mintavételezési frekvencia, mértékegysége: 1/s), N (átlagolandó képkockák száma), EPS (küszöbérték az átlagos különbségre).  
A bőrszín szerinti szegmentálás működésének befolyásolása érdekében meg tudjuk adni a HSV színtérben történő küszöböléshez használandó alsó és felső küszöbértéket. A H értéket 0-360 fokig terjedő skálán, az S és a V értékeket pedig 0-100%-ig terjedő skálán adhatjuk meg (az opencv által elvárt H: 0-179, S: 0-255, V: 0-255 skálákra történő átváltást a *ColorSegmenter* osztály *convert_HSV_to_opencv_values()* metódusa végzi).  
A HSV küszöbértékek beállítását segíti az aktuális küszöbértékekből meghatározott HSV maszk videófolyamon történő megjelenítése, ehhez a "HSV maszk megjelenítése (ellenőrzéshez)" címkéjű jelölőnégyzet kell bepipálni.  
A számszerű értékeket tartalmazó cellák módosításainak érvényesítéséhez a "Beállítások alkalmazása" gombra kell kattintani.  

A "játék indítása" gombra kattintva elkezdődik a játékosok pontszámainak számítása. Kezdetben 0-0 az állás, majd minden érvényes kör után (azaz ha mindkét kéz látszódik a kimerevített képen és mindkét kezet sikerült is osztályozni) eggyel növekszik a nyertes játékos pontszáma. A "pontszám nullázása" gombra történő kattintás leállítja a játékot és kinullázza a pontokat.  

**Hasznos tippek:**  
* Az alkalmazást nagyítsd ki teljes képernyőre, így jobban látszódik a webkamera képe. Ez fontos ahhoz, hogy lássátok hogy megfelelően pozicionáljátok-e a kezeiteket játék közben, mindkét kéznek jól kell látszódnia a helyes szegmentálás és felismerés érdekében.
* Érdemes külön webkamerát használni ha van rá lehetőség a laptop beépített webkamerája helyett. Egy különálló webkamerát sokkal könnyebb úgy pozicionálni, hogy egy minél homogénebb háttérre nézzen, ami nagyban segíti a felismerés pontosságát, főleg a CNN osztályozó esetében.
* A webkamera képe alapértelmezetten meg van tükrözve (laptopba beépített webkamera esetén ez jó beállítás). Ha különálló webkamerát használsz, akkor érdemes kikapcsolni a tükrözést, ehhez a főprogramként szolgáló *gui.py* szkriptben a *RockPaperScissorsGUI* osztály konstruktorában az első attribútum (*self.mirror_frame*) értékét *True-ról* írd át *False-ra*.
* A játék indítása előtt érdemes finomhangolni a mozgás/megállás érzékelés és a HSV színtérben való küszöbölés paramétereit. A mozgás/megállás érzékelés akkor van jól kalibrálva, ha a kezedet egy helyben tartva az alkalmazásban megjelenik a kezedről a kimerevített kép, majd másik szimbólumra váltva megjelenik az újabb kimerevített kép (ehhez a kezed nem is kell fel-le mozgatnod, csak a kézfejed mozog pl. kőről papírra). A HSV küszöbértékek beállítását nagyban elősegíti a HSV maszk megjelenítésének bekapcsolása. Akkor megfelelőek a küszöbértékek, ha a kezeid szinte teljesen, minél kevesebb lyukacskával "felvilágítanak", a háttérben viszont nem világít fel semmi.
* Ha a CNN osztályozó nem megfelelően ismeri fel a szimbólumokat, akkor érdemes ellenőrizni, hogy pontosan mit is kap meg a CNN. Az alkalmazás kimenti merevlemezre az összes képkivágást amit a CNN-nek továbbít, ezeket az *src/gui_images_sent_to_cnn* mappában megtekinthetjük. Ha azt látjuk hogy nem látszódik megfelelően a kéz vagy nagyon heterogén a háttér, az magyarázhatja a felismerési problémákat.


## Komponensek részletesebb bemutatása

### 1. Webcam stream feldolgozás, mozgás érzékelés

A webkamera videófolyamát feldolgozó szkriptek az *src/Webcam* mappában vannak.

A *Webcam* osztály a konstruktorában megnyitja a webkamerát, a read() metódusa kiolvas belőle egy képkockát és visszaadja azt, a destruktorában pedig felszabadítja a lefoglalt erőforrást (a webkamerát).  

A *save_webcam_img_on_btnpress.py* és a *save_webcam_img_at_intervals.py* szkriptek a webkamerából gombnyomás hatására illetve adott időközönként kiolvasnak egy képkockát és lementik azt a megadott helyre a merevlemezen. Az időközönként mintavételező szkriptet a CNN tanító adatainak begyűjtésére használtuk, segítségével pl. 10 FPS mellett 10 perc alatt 10 * 60 * 10 = 6000 kép készíthető a kezünkről.  

A *MovementDetector* osztály egy képkocka sorozat alapján meg tudja állapítani, hogy van-e mozgás az utolsó képkockán. Egymást követő képkockák pixelértékeinek különbözetét átlagolja ki, majd ezt összehasonlítja egy megadott küszöbértékkel: ha a kiszámolt érték alatta van, akkor az utolsó képkockán nincs mozgás, egyébként igen. Finomhangolásához 3 paraméter beállítása szükséges: FPS (képkocka mintavételezési frekvencia), N  (kiátlagolandó képkockák száma), EPS (küszöbérték).


### 2. Kezek szín szerinti szegmentálása, szétválasztásuk két külön képre

A kezek szín szerinti szegmentálását és két külön képre történő szétválasztását végző szkriptek az *src/ColorSegmenter* mappában vannak.

A *HandSegmenter* osztály *segment()* metódusa az input képet BGR színtérből HSV színtérbe konvertálja, majd a konstruktor paraméterként megkapott alsó és felső HSV határértékkel küszöbölve egy maszkot állít elő. Az így kapott maszkon morfológiai szűrést is végez (erózió-dilattáció-dilattáció-erózió).  
Az *extract_hand_crops()* metódusa a *segment()* metódus által készített maszkon összefüggő komponenseket keres. A morfológiai szűrésen átjutott kicsi zajfoltokat (kis méretű komponenseket) eldobjuk. A maradékból (elég nagy méretű komponensekből) vesszük a két legnagyobbat, úgy vesszük hogy ezek a kezek. Ezután az *extend_to_square()* metódus segítségével kinyerjük ezt a két komponenst a képből, úgy hogy kivágunk a középpontjuk körül egy  megadott oldalhosszúságú négyzetet (ahol ez a négyzet kilóg a képből, ott egy megadott kitöltőszínnel töltjük ki). A komponensek négyzetes kivágásra a CNN miatt van szükség, ez a modell egy olyan négyzetes input képet vár, amin pontosan 1 kéz van.  


### 3. Kéz osztályozása betanított CNN segítségével

A CNN osztályozó szkriptjei az *src/CNNClassifier* mappában vannak.

A *CNN* osztály a háló architektúráját definiálja. A háló 3 konvolúciós blokkot tartalmaz, egy-egy blokk pedig 2 konvolúciós és egy max pooling réteget. Erre jön aztán egy osztályozó fej 2 lineáris réteggel, amelynek 3 kimeneti neuronja van, ezek az egyes osztályoknak felelnek meg (kő, papír, olló).

A *CNNClassifier* osztály jelenti ennek a komponensnek a publikus interfészét. Konstruktorában betölti a betanított CNN modell súlyait. A *predict()* metódusa a paraméterben kapott képre futtatja a modellt, majd a 3 kimeneti neuronon megjelent értékekből egy softmax "réteggel" valószínűségi eloszlást készít. Visszatérési értéke a 3 valószínűség közül a legnagyobb, valamint az ehhez tartozó osztálycímke.

A *train.py* szkript a CNN modell tanítását vezérli. Összegyűjti a tanító és kiértékelő adathalmaz képeinek útvonalait és osztálycímkéit, adat augmentációs transzformációkat definiál a tanító adatok diverzifikálása érdekében, példányosítja az adat betöltőket (DataLoader-ek), a CNN modellt, az optimalizálót, a tanulási ráta ütemezőket és elindítja a tanítási ciklust. Minden iterációban kiszámolja a validációs halmazon elért találati arányt, pontosságot, fedést, F1-mértéket és menti ezeket az eredményeket csv formátumban. Minden iterációban ellenőrzi azt is, hogy a találati arány az adott epoch-ban jobb-e mint az eddig elért legjobb, ha igen, akkor menti a modell súlyait (egyébként is menti, de ekkor "model_checkpoint_best.pth" névvel, így később könnyen újra betölthető a legjobb modell). A tanítás végén a teszt halmazon is kiértékeli a legjobb modellt, ekkor a validációs halmazon is mért metrikákon felül tévesztési mátrixot is számol (lásd *results* mappa).

A *balance_person_distribution_with_offline_spatial_augmentation.py* szkript offline geometriai adat augmentációs transzformációkat hajt végre bizonyos képeken. Az adathalmaz személy szerinti eloszlása sajnos nem egyenletes, saját magamról sokkal több képet tudtam készíteni mint másokról, így a háló hajlamos volt túlságosan rátanulni az én kezeimre és kevésbé volt képes általánosítani mások kezeire. Ezzel a szkripttel geometriai transzformációkkal mesterségesen megnöveltem a többi személyről készült képek számát, ezzel kiegyensúlyozottabbá téve a képek személyek szerinti eloszlását. Azért kellett ehhez offline augmentáció, mert ezeket a validációs halmazba szántam, ami nem változhat iterációról iterációra, mert az inkonzisztens teljesítménymérést eredményezne.

A *weighted_random_sampler_test.py* szkript feladat hasonló mint az előző szkripté, a képek személyek szerinti eloszlását hivatott kiegyensúlyozni, de emellett még az osztálycímkék szerinti kiegyensúlyozásért is felelős. További különbség az előző szkripthez képest, hogy ez nem offline augmentációt végez, és nem is a validációs halmazra vonatkozik, hanem online (a tanítás közben) történik és a tanító adathalmazra alkalmazom. Hatására a tanító adatbetöltő (DataLoader) olyan valószínűségek szerint választ az egyes képekből, hogy az személyek szerint kiegyensúlyozottabb, osztálycímkék szerint pedig tökéletesen kiegyensúlyozott legyen.


### 4. Kéz osztályozása MediaPipe Hands segítségével

A MediaPipe Hands osztályozó szkriptjei az *src/MediaPipeClassifier* mappában vannak.


### 5. Játékmenet vezérlés

A játékmenetet vezérlő szkriptek az *src/Game* mappában vannak.

A *GameLogic* osztály definiálja a kő-papír-olló játék szabályait (melyik szimbólum melyik szimbólumot üti). A *register_round()* metódusa paraméterben várja a bal és a jobb oldali játékos által mutatott szimbólumot, majd a szabályok alapján meghatározza a kör eredményét és növeli a nyertes játékos pontszámát.


### 5. GUI

A grafikus felhasználói felületetet definiáló szkript és egyben főprogram az *src/gui.py*.

A *RockPaperScissorsGUI* osztály definiálja a felhasználói felület küllemét (gombok, widget-ek) és rendeli hozzá az egyes gombokhoz a gomb megnyomásának hatására végrehajtandó viselkedést. A felhasználói felület létrehozásához a TCL/TK grafikus függvénykönyvtárra épülő Python-os tkinter könyvtárra támaszkodik.  

Adott funkció végrehajtását a funkcióért felelős komponensnek delegálja, ezért adattagként példányosítja a *Webcam*, a *MovementDetector*, a *HandSegmenter*, a *CNNClassifier*, a *MediaPipeRecognizer* és a *GameLogic* osztályokat.

A *_camera_tick()* metódus 25 ezredmásodpercenként meghívódik, ez biztosítja az alkalmazásban megjelenített webkamera videófolyam folytonosságát valamint a folyamatos mozgásérzékelést és a megálláskor bekövetkező kiértékelést (osztályozást) is.  
A képkockát a *Webcam-től*  kéri le, majd továbbítja a *MovementDetector-nak*, amely visszajelez hogy mozognak-e még a kezek, vagy már megálltak. Ha megálltak, akkor az aktuálisan kiválasztott osztályozótól függően vagy a *HandSegmenter-nek* majd a *CNNClassifier-nek*, vagy közvetlenül a *MediaPipeRecognizer-nek* továbbítja a képeket/képet osztályozásra. Ha kevesebb mint két kéz látható a képen, akkor hibaüzenetet ír ki a felhasználónak. Ha látszódik mind a két kéz, akkor kiírja az osztályozó által meghatározott osztálycímkéket, CNN osztályozó esetén a valószínűséget is. Ha mind a két osztálycímke érvényes volt, akkor az osztálycímkéket továbbítja a *GameLogic-nak*, amely elszámolja a kört és a pontszámokat.

