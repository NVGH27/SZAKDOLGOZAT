# Hálózatrekonstrukció közöttiségi centralitás alapján (NR-BC)

BSc szakdolgozathoz készült programkód és mérési eredmények. A dolgozat Lozano és Rodríguez (2021) „Network reconstruction from betweenness centrality by artificial bee colony” című tanulmányában bemutatott algoritmus egyszerűsített, Python nyelvű megvalósításával foglalkozik. A vizsgálat során a mesterséges méhkolónia algoritmus (ABC-NR) és a szimulált hűtés (SA) teljesítményének összehasonlítása történik kisebb, mesterségesen előállított gráfokon.

A hálózatrekonstrukciós feladat célja olyan gráf meghatározása, amelynek közöttiségi centralitási (BC) értékei a lehető legkisebb mértékben térnek el a megadott célértékektől. Az eltérést az ε célfüggvény méri, amely a normalizált centralitási értékek négyzetes eltéréseinek összege.

## Fájlok

| Fájl | Tartalom |
|---|---|
| `nrbc.py` | A közöttiségi centralitás és a célfüggvény számítása, az A/D operátor, az ABC-NR és SA algoritmusok, valamint a rekonstrukciós mérőszámok |
| `test_nrbc.py` | Automatikus tesztek |
| `experiments.py` | A kísérletek futtatása és az eredmények mentése CSV-formátumban |
| `summarize.py` | Statisztikai kiértékelés, összesítő táblázatok és ábrák készítése |
| `plot_thesis.py` | A rekonstrukciós hibák ábrázolása gráftípus és gráfméret szerint |
| `run_all.sh` | A tesztek, a 60 másodperces összehasonlítás és a `p_ls`-vizsgálat egymás utáni futtatása |
| `demo.py` | Az ABC-NR algoritmus bemutatása egy 20 csúcsos BA-gráfon |
| `compare_algos.py`, `compare_ls.py` | Előzetes, kisebb kísérletekhez készült segédprogramok |
| `requirements.txt` | A felhasznált Python-csomagok és verzióik |

## Telepítés

A megvalósításhoz és a teszteléshez Python 3.14.3 került felhasználásra.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Használat

### Automatikus tesztek

```bash
python -m unittest -v test_nrbc
```

### Bemutató futtatása

```bash
python demo.py
```

Az alapértelmezett időkeret 30 másodperc, amely parancssori argumentummal módosítható.

### Az algoritmusok összehasonlítása

A fő kísérletsorozat 18 gráfot, három algoritmuskonfigurációt és öt különböző véletlenszám-generálási kezdőértéket tartalmaz. A futások időkerete 10 másodperc, a futások teljes száma 270.

```bash
python experiments.py compare --time 10 --seeds 5 --sizes 20 50 --graphs 3 --jobs 3 --out results_v2
```

Az eredmények kiértékelése:

```bash
python summarize.py results_v2/compare.csv
python plot_thesis.py results_v2/compare.csv compare_eps_grouped.png
```

### Hosszabb időkeretű összehasonlítás

Kiegészítő vizsgálat az 50 csúcsos gráfokon, 60 másodperces időkerettel.

```bash
python experiments.py compare --time 60 --seeds 5 --sizes 50 --graphs 3 --jobs 3 --out results_60s
python summarize.py results_60s/compare.csv
```

### A cikk időkeretével végzett vizsgálat (900 másodperc)

Kiegészítő vizsgálat az 50 csúcsos gráfokon az eredeti tanulmány 900 másodperces időkeretével. A vizsgálatban az ABC-NR két `p_ls` értékkel (0,25 és 0,66), valamint az SA `N_sa = 50` beállítással szerepel, gráfonként 3 seeddel, összesen 81 futással. Az SA `N_sa = 2000` változata az időigény miatt nem szerepel. A futás hosszú: három párhuzamos folyamattal a becsült idő legfeljebb körülbelül 6,75 óra. A `run_all.sh` ezt a mérést nem indítja.

```bash
python experiments.py long --time 900 --seeds 3 --sizes 50 --graphs 3 --jobs 3 --out results_900s
python summarize.py results_900s/long.csv
```

### A lokális keresés vizsgálata

A lokális keresésre fordított időhányad (`p_ls`) hatásának vizsgálata négy különböző paraméterérték mellett.

```bash
python experiments.py pls --time 10 --seeds 5 --sizes 20 50 --graphs 3 --jobs 3 --out results_pls
python summarize.py results_pls/pls.csv
```

### További beállítások

Az `experiments.py` elérhető parancssori kapcsolói:

```bash
python experiments.py --help
```

A `--jobs` paraméter a párhuzamos folyamatok számát határozza meg. Értéke nem haladhatja meg a processzor logikai magjainak számát.

A megszakított kísérletek az eredeti parancs ismételt futtatásával folytathatók. Eltérő mérési beállítások vagy az algoritmusok módosítása esetén új eredménymappát kell megadni.

## Eredménymappák

| Mappa | Tartalom |
|---|---|
| `results_v2/` | A fő kísérletsorozat eredményei 10 másodperces időkerettel |
| `results_60s/` | Az 50 csúcsos gráfokon végzett kiegészítő összehasonlítás 60 másodperces időkerettel |
| `results_pls/` | A lokális keresés időarányának vizsgálata |
| `results_900s/` | A 900 másodperces vizsgálat eredményei az 50 csúcsos gráfokon |

A nyers mérési CSV-fájlok minden sora egy futás eredményét tartalmazza. A rekonstrukciós mérőszámok mellett a mérési beállítások és a futási statisztikák is rögzítésre kerülnek.

A statisztikai kiértékelés külön CSV-fájlokban tartalmazza a gráfpéldányonkénti és gráfméretenkénti összesítéseket, az átlagos rangokat és a statisztikai próbák eredményeit.

## A mérések korlátai és reprodukálhatósága

- Az algoritmusok rögzített időkerettel futnak, ezért az elvégzett iterációk és célfüggvény-kiértékelések száma függ a számítógép teljesítményétől és aktuális terhelésétől. A rögzített véletlenszám-generálási kezdőértékek ezért nem garantálják a mérési eredmények pontos reprodukálhatóságát.
- A mérések Intel Core i5-1035G1 processzorral és 16 GB memóriával rendelkező, Linux operációs rendszerű számítógépen készültek, három párhuzamos folyamat használatával.
- A megvalósítás nem alkalmaz dinamikus centralitásfrissítést. A közöttiségi centralitás értékeinek meghatározása Brandes algoritmusával, teljes újraszámítással történik.
- Az eredmények az alkalmazott gráfméretekre, gráftípusokra, algoritmusparaméterekre és időkeretekre vonatkoznak.

## Szakirodalmi alap

Lozano és Rodríguez (2021): *Network reconstruction from betweenness centrality by artificial bee colony*.