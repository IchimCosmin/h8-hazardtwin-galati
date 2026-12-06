# H8 HazardTwin: Galați, Dunăre

Mini digital twin pentru IC3 (SIVA, an II): **detecția inundației din serii multi-temporale Sentinel-1**
pentru municipiul Galați și lunca Dunării (confluența cu Siretul și Prutul).
Clientul este Primăria Galați (CLSU), iar decizia este alerta de inundație.

| Strat | Stare |
|---|---|
| CP0 Concept | gata |
| CP1 Observații | pipeline de ingestie SEN12FLOOD, data card, tabel SOA |
| CP2 Reprezentare | anomalia față de imaginile anterioare vs. dB brut; baseline Otsu; split spațial (`features.py`, `learn.py`) |
| CP3 Învățare | metodă vs. baseline-uri pe split spațial, 5 seed-uri, IC 95 % (`learn.py`, `docs/results_v1_H8.csv`); scenariul de alertă pe Galați (`galati.py`, `docs/galati/`) |
| **CP4 Predicție / detecție** | leave-one-region-out pe 21 de regiuni, ablație pe surse (S1 VV/VH/istoric, S2), calibrare (`cp4.py`, `docs/results_cp4_H8.csv`); Galați verificat pe harta EMSR758 (`docs/cp4_galati_eval.py`); decizie: pivot parțial |

## Instalare

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install -e .[dev]
```

## Date

SEN12FLOOD nu se pune în repo (12,2 GB). Se descarcă de pe
[IEEE DataPort](https://ieee-dataport.org/open-access/sen12-flood) (doi:10.21227/w6xz-s898), cu cont IEEE gratuit,
și se dezarhivează, de exemplu în `D:\data\SEN12FLOOD`. Folderul (după dezarhivare: `SEN12FLOOD\SEN12FLOOD`) trebuie să conțină `S1list.json`, `S2list.json` și folderele secvențelor:
`0001 … 0336` (train oficial) și `0 … 67` (test oficial).

## Rulare

```bash
python -m h8twin.cli ingest --root D:\data\SEN12FLOOD --out outputs   # index + split + statistici pentru data card
python -m h8twin.cli figure --out outputs --seq 1                     # figura CP1: fracția de apă întunecată vs. etichetă
python -m h8twin.cli learn --root D:\data\SEN12FLOOD --out outputs   # CP3: trăsături + 5 metode x 5 seed-uri -> results_v1_H8.csv
python -m h8twin.cli galati --out outputs                            # CP3: seria S1 pe Galați + scenariul de alertă (internet)
python -m h8twin.cli cp4 --root D:\data\SEN12FLOOD --out outputs     # CP4: S2, LORO pe 21 de regiuni, ablație, calibrare, scoruri Galați
python docs/emsr758_tile_labels.py <EMSR758 AOI03 dezarhivat> docs/galati/emsr758_tiles.csv   # etichete pe tile (geopandas)
python docs/cp4_galati_eval.py outputs/galati_scores_cp4.csv docs/galati/emsr758_tiles.csv docs/galati/galati_rules_cp4.csv
pytest -q                                                             # teste pe un set sintetic cu același format
```

Tot proiectul rulează și în Kaggle, fără instalare: `notebooks/h8_cp3_galati_kaggle.ipynb` (dataset Kaggle
*SEN12FLOOD: Flood Detection Dataset*, Internet on, CPU, circa 28 de minute) clonează acest repo și rulează
`ingest`, `learn` și `galati`. Varianta veche, fără Galați: `notebooks/h8_cp3_kaggle.ipynb` (circa 15 minute).
Comanda `galati` are nevoie de `pip install -e .[galati]` (pystac-client, planetary-computer, bottleneck).

Ce produce `ingest`:

- `outputs/index.csv`: un rând pe imagine (senzor, secvență, dată, FLOODING, FULL-DATA-COVERAGE, orbită, fișiere găsite);
- `outputs/split.csv`: împărțirea train/test pe secvențe, grupate pe regiuni de 2°×2°, ca să nu existe scurgere spațială;
- `outputs/stats.json`: cifrele din data card (număr de imagini, revizitare, % inundat, goluri, scurgerea split-ului oficial).

Rezultatul CP1 (vezi [docs/datacard_H8.md](docs/datacard_H8.md)): 335 de secvențe, 3957 de imagini S1 și 3131 S2. Split-ul oficial
are scurgere spațială (67 din 68 de secvențe de test sunt la mai puțin de 10 km de train), așa că folosesc un split spațial
pe regiuni de 2°: 258 de secvențe în train și 77 în test.

![CP1](docs/fig_cp1_sequence.png)

## CP2: reprezentare, baseline, protocol

- **Reprezentarea aleasă:** anomalia față de trecut, adică VV/VH în dB minus mediana pe pixel a cel mult 6 imagini
  anterioare de pe aceeași orbită (13 trăsături). **Alternativa:** dB brut dintr-o singură imagine (29 de trăsături).
- **Baseline:** prag Otsu global pe histograma VV din train + prag pe aria întunecată: 0,56 [0,49; 0,63] balanced accuracy;
  aceeași regulă pe anomalie (Δ < −3 dB): 0,58 [0,53; 0,63]. Pragul Otsu iese −7 … −9,25 dB, nu −18 dB.
- **Protocol:** split spațial pe celule de 2° × 2° (21 de grupuri, serii întregi), 20 % din serii în test, 5 seed-uri,
  IC 95 % (t) și diferențe pereche. Split-ul oficial are scurgere, iar setul are un singur sezon, deci nu se poate temporal/LOYO.

![CP2](docs/fig_cp2_representation.png)

Figura se regenerează cu `python docs/make_fig_cp2.py <root SEN12FLOOD> docs/fig_cp2_representation.png 1 2019-03-18`.

## CP3: rezultate v1

Sarcina: eticheta FLOODING pe imagine, din Sentinel-1 VV/VH (3891 de imagini cu fișiere, 335 de serii). Split spațial pe
celule de 2° × 2° (20 % din serii în test), repetat pe 5 seed-uri; IC 95 % cu t peste seed-uri.

| Metodă | Bal. acc. [IC 95 %] | F1 [IC 95 %] | AUC [IC 95 %] | Split oficial* |
|---|---|---|---|---|
| B0 majoritar | 0,50 [0,50; 0,50] | 0,00 | 0,50 | 0,50 |
| B1 prag Otsu (o imagine) | 0,56 [0,49; 0,63] | 0,48 [0,15; 0,82] | 0,51 [0,35; 0,67] | 0,54 |
| B2 prag pe schimbare (serie) | 0,58 [0,53; 0,63] | 0,44 [0,15; 0,74] | 0,61 [0,57; 0,66] | 0,60 |
| M1 GBM o imagine | 0,61 [0,46; 0,76] | 0,45 [0,15; 0,75] | 0,65 [0,44; 0,86] | 0,80 |
| **M2 GBM + anomalie temporală** | **0,73 [0,64; 0,82]** | 0,55 [0,21; 0,90] | 0,79 [0,68; 0,90] | 0,91 |

Diferențe pereche (bal. acc.): M2 − B1 = +0,17 [+0,03; +0,32]; M2 − B2 = +0,15 [+0,02; +0,28];
M2 − M1 = +0,12 [+0,01; +0,22]; **M1 − B1 = +0,06 [−0,11; +0,22]** (rezultat negativ: GBM pe o singură imagine nu se
distinge de Otsu). *Split-ul oficial are scurgere spațială; e rulat o dată, doar pentru comparație.
Toate valorile, pe seed: [docs/results_v1_H8.csv](docs/results_v1_H8.csv) (md5 `80403936d254e9aeabc21f35cf91bedc`).

![CP3](docs/fig_cp3_results.png)

Figura se regenerează cu `python docs/make_fig_cp3.py docs/results_v1_H8.csv docs/fig_cp3_results.png`.

### Galați: scenariul de alertă (rezultat negativ)

Comanda `galati` citește seria Sentinel-1 peste județul Galați din Microsoft Planetary Computer (colecția
`sentinel-1-rtc`, fără cont; γ0 convertit aproximativ la σ0 cu −0,98 dB), o taie în 80 de tile-uri de 5 km
(EPSG:32635, 10 m) și calculează aceleași trăsături ca pe SEN12FLOOD; istoricul e pe tile și pe orbita relativă.
M2 e antrenat pe tot SEN12FLOOD și aplicat **fără reantrenare**. Fereastra evenimentului: 13–30 sept. 2024
(inundațiile din 14 sept. 2024, Copernicus EMS EMSR758).

| | |
|---|---|
| Treceri S1 | 131 (ASC 58, DES 36, DES 109), 122 cu ≥ 3 imagini anterioare pe aceeași orbită |
| Tile-uri semnalate (P ≥ 0,5), treceri fără eveniment | **48 %** (toate cele 118 treceri au cel puțin o alertă; 77 % în decembrie) |
| Tile-uri semnalate, cele 4 treceri din fereastră | 80 % (14.09), 50 %, 46 %, 51 % |
| Treceri fără eveniment cu ≥ 80 % tile-uri semnalate | 20 % |
| La P ≥ 0,9 | 17 % fără eveniment vs. 24 % în fereastră |

Concluzie: pe Galați modelul reacționează la sezon și la umezeala solului, nu la apă; trecerea din timpul viiturii
nu iese din zgomot, iar semnalul de întunecare (Δ < −3 dB) nu crește. Nu e încă o alertă utilizabilă pentru CLSU.
Ieșirile: [docs/galati/](docs/galati/) (`galati_passes.csv`, `galati_summary.json`, `galati_tiles.csv`);
scorurile pe tile (`galati_tile_scores.csv`, 0,9 MB) rămân în output-ul notebook-ului Kaggle.

![Galați](docs/fig_cp3_galati.png)

Figura se regenerează cu `python docs/make_fig_galati.py docs/galati docs/fig_cp3_galati.png`.

## CP4: cazuri nevăzute, ablație pe surse, decizia de pivot

Notebook: `notebooks/h8_cp4_kaggle.ipynb` (Kaggle, Version 3, CPU, circa 45 de minute), comanda `cp4`.
Fiecare din cele 21 de regiuni de 2° × 2° e prezisă de modele antrenate pe celelalte 20; predicțiile out-of-fold
se pun împreună, iar IC 95 % vine dintr-un bootstrap pe regiuni (2000 de eșantioane). Toate valorile:
[docs/results_cp4_H8.csv](docs/results_cp4_H8.csv).

| Metodă (LORO, 3891 imagini) | Bal. acc. [IC 95 %] | AUC [IC 95 %] |
|---|---|---|
| B1 prag Otsu (o imagine) | 0,54 [0,50; 0,59] | 0,45 [0,28; 0,70] |
| B2 prag pe schimbare (serie) | 0,60 [0,55; 0,64] | 0,61 [0,58; 0,65] |
| M1 GBM o imagine | 0,60 [0,54; 0,69] | 0,62 [0,52; 0,75] |
| **M2 GBM + anomalie temporală** | **0,70 [0,60; 0,80]** | **0,75 [0,60; 0,88]** |

M2 − B1 = +0,16 [+0,03; +0,27]; M2 − B2 = +0,11 [+0,03; +0,20]; M2 − M1 = +0,10 [+0,01; +0,16].

**Ablația pe surse** (același model, LORO, Δ față de S1 complet): fără istoricul S1 −0,10 [−0,16; −0,01];
doar istoricul −0,08 [−0,11; −0,04]; fără VH −0,01 [−0,07; +0,03]; fără VV −0,04 [−0,12; +0,02];
+ Sentinel-2 +0,02 [−0,07; +0,08]. Pe imaginile care au S2 (79 %), S2 singur pierde −0,09 [−0,21; −0,01] față de M2.
Pe toate imaginile, „doar S2” pare bun (0,72) doar pentru că S2 lipsește la 39 % din imaginile inundate și la 11 %
din celelalte: modelul învață norii.

**Galați, 14.09.2024 (an, zonă și eveniment nevăzute).** EMSR758 a cartografiat apa doar în AOI03 Pechea (FEP din
aceeași trecere S1, DEL din PAZ, 15.09); pentru Cudalbi, Jorăști și Liești delimitarea nu s-a putut face din satelit.
Pe cele 24 de tile-uri din AOI, M2 nu ordonează tile-urile inundate (AUC 0,49 față de DEL) și dă 352 de alarme
false la 30 de zile în județ. Anomalia relativă de „apă nouă” (scor z față de celelalte tile-uri din aceeași trecere,
prag = cuantila 99,5 din oct. 2023 – aug. 2024) are AUC 0,89, prinde 4 din 10 tile-uri inundate fără alarme false în
zona Pechea și dă 4 alarme false la 30 de zile după eveniment. Regula a fost aleasă după ce am văzut evenimentul:
rezultat explorator, de validat pe alt eveniment. Detalii: [docs/galati/galati_rules_cp4.csv](docs/galati/galati_rules_cp4.csv).

![CP4](docs/fig_cp4_galati.png)

**Decizia: pivot parțial.** Păstrez reprezentarea (anomalia temporală S1, susținută de LORO și transferabilă fizic),
renunț la probabilitatea clasificatorului antrenat pe SEN12FLOOD ca alertă pentru Galați și la Sentinel-2 în alertă;
alerta devine un detector de schimbare calibrat pe istoricul local, de validat la CP5.

## Structură

```
src/h8twin/sen12flood.py   parsare JSON, căutare fișiere, citire S1 în dB, tensor (T, 2, H, W), split spațial
src/h8twin/stats.py        statistici pentru data card
src/h8twin/features.py     trăsături pe imagine: distribuția VV/VH + anomalia față de imaginile anterioare (aceeași orbită)
src/h8twin/learn.py        experimentul CP3: B0, B1 Otsu, B2 prag pe schimbare, M1/M2 gradient boosting, IC pe seed-uri
src/h8twin/figures.py      figura CP1 (fracția de pixeli VV < -18 dB vs. etichetă)
src/h8twin/galati.py       seria S1 pe Galați (Planetary Computer), tile-uri de 5 km, trăsături, alerta M2
src/h8twin/cp4.py          CP4: trăsături S2, leave-one-region-out, ablația pe surse, bootstrap pe regiuni, calibrare, scoruri Galați
src/h8twin/cli.py          comenzile ingest / figure / learn / galati / cp4
notebooks/h8_cp4_kaggle.ipynb  CP4, rulabil în Kaggle (clonează repo-ul)
notebooks/h8_cp3_galati_kaggle.ipynb  tot proiectul + Galați, rulabil în Kaggle
notebooks/h8_cp3_kaggle.ipynb  varianta fără Galați
docs/results_v1_H8.csv     rezultatele CP3 (run / summary / paired_diff)
docs/results_cp4_H8.csv    rezultatele CP4 (loro_pooled / paired_diff / s2_subset / per_region / calibration)
docs/cp4_regions.csv       cele 21 de regiuni (imagini, secvențe, rata de inundație, centroid)
docs/emsr758_tile_labels.py, cp4_galati_eval.py, make_fig_cp4.py  etichetele EMSR758, regulile de alertă, figura CP4
docs/galati/               ieșirile comenzii galati + etichetele EMSR758 pe tile + regulile de alertă CP4
docs/make_fig_cp2.py, make_fig_cp3.py, make_fig_galati.py  figurile CP2, CP3 și Galați
gee/galati_s1_timeseries.js  alternativa GEE (nefolosită: seria vine din Planetary Computer)
docs/datacard_H8.md        data card
docs/soa_H8.md             tabelul SOA (10 articole)
docs/stats_cp1.json        rezultatul ingest pe SEN12FLOOD (metadate complete, pixeli pe 4 secvențe)
tests/                     test end-to-end pe date sintetice
```

## Licențe

Codul: MIT. Harta de referință: Copernicus Emergency Management Service, EMSR758 (© European Union, 2024). Seria Galați: date Copernicus Sentinel-1 (2023–2025) procesate de Microsoft Planetary Computer. SEN12FLOOD conține date Copernicus Sentinel modificate (2018–2019), sub Termenii și condițiile Sentinel.
