# Module 07 – Generalisierung auf Bearbeitungszeitverteilungen und Produktionsstrukturen

**Industrial AI Scheduling | Stand: 06.12.2026**

## 1. Forschungsziel

Die in Module 06 entwickelten Non-delay- und Top-K-Rollout-Strategien werden auf neue deterministische JSSP-Instanzen übertragen. Das Modell wurde auf 20×20 mit gleichverteilten Bearbeitungszeiten trainiert. Keine Änderung der Gewichte, kein erneutes Training. Module 07 entwickelt keine weitere Strategie; es prüft, ob die bisherigen Verbesserungen über die ursprüngliche Konfiguration hinaus bestehen.

## 2. Module 07.1 – Distribution Generalization

Die Verteilung beschreibt die Bearbeitungszeiten **verschiedener Operationen** einer Instanz (400 Operationen bei 20×20), nicht zufällige Wiederholungen derselben Operation. Alle Zeiten sind beim Planen bekannt. Nominale und tatsächliche Zeit sind identisch. Keine Störungen, keine neuen Aufträge.

Vier Verteilungen, zehn Seeds 42–51, sieben Methoden, eine Wiederholung: 280 Läufe. Für denselben Seed bleiben Maschinenroute und Gesamtarbeit konstant. Ausgangspunkt ist die ursprüngliche Uniform-Instanz; die Transformation verwendet u=(p−0,5)/99.

| Verteilung | Transformation vor Skalierung |
|---|---|
| Uniform | ursprüngliche ganzzahlige Zeiten 1–99 |
| Normal | 50 + 20 Φ⁻¹(u) |
| Lognormal | exp(ln(50) − 0,6²/2 + 0,6 Φ⁻¹(u)) |
| Bimodal | zwei quantilbasierte Normal-Komponenten mit Zentren 20 und 80, Standardabweichung 10 |

Die Werte werden auf mindestens 1 begrenzt, skaliert und ganzzahlig gerundet. Verbleibende Einheiten werden nach Rundungsrest zugeteilt, sodass die Summe exakt der Uniform-Instanz entspricht. Dies ist eine gepaarte, kontrollierte Transformation, keine unabhängige Stichprobe aus idealen Verteilungen. Varianz und Maschinenlasten bleiben nicht konstant. Die tatsächliche Verteilung kann von der theoretischen Form abweichen. Die Implementierung enthält entsprechende Assertions; die Ergebnis-CSV mit Instanzmerkmalen aus 07.1 liegt hier nicht vor.

## 3. Ergebnisse 07.1

Aus 280 Konsolenlogeinträgen berechnete mittlere Makespan:

| method           |   bimodal |   lognormal |   normal |   uniform |
|:-----------------|----------:|------------:|---------:|----------:|
| fddmwr           |    2132.3 |      2208   |   1983.9 |    2111.9 |
| gnn_delta_0      |    2052   |      2030.6 |   1912.3 |    1983.9 |
| gnn_nd_top3      |    1807.2 |      1843   |   1739.8 |    1809   |
| gnn_unrestricted |    2127.1 |      2104   |   2017.9 |    2095.3 |
| mwr_nd_top3      |    1822.3 |      1829.5 |   1725   |    1790.3 |
| nondelay_fddmwr  |    1922.2 |      1946.5 |   1832   |    1913.5 |
| nondelay_mwr     |    1944.2 |      1920.1 |   1817.1 |    1874.2 |

Mittlere Laufzeit (ms), einzelne Messung pro Instanz:

| method           |   bimodal |   lognormal |   normal |   uniform |
|:-----------------|----------:|------------:|---------:|----------:|
| fddmwr           |     12.08 |       13.85 |    12.31 |     12.1  |
| gnn_delta_0      |    531.67 |      519.66 |   556.43 |    558.81 |
| gnn_nd_top3      |    917.58 |      939.87 |   946.75 |    942.73 |
| gnn_unrestricted |    557.15 |      537.49 |   554.01 |    582.46 |
| mwr_nd_top3      |    453.9  |      449.82 |   444.06 |    450.57 |
| nondelay_fddmwr  |      8.62 |        9.26 |     8.8  |      8.32 |
| nondelay_mwr     |      8.32 |        8.36 |     8.76 |      7.99 |

Gepaarte relative Lücken gegenüber der jeweils besten der drei Einzelheuristiken, Verbesserung gegenüber Original-GNN sowie Lücke gegenüber MWR-Rollout (Prozent):

| distribution   |   gap_original |   gap_nd |   gap_rollout |   gain |   relative_rollout |
|:---------------|---------------:|---------:|--------------:|-------:|-------------------:|
| bimodal        |          11.41 |     7.55 |         -5.35 |  14.86 |              -0.83 |
| lognormal      |          10.68 |     6.82 |         -3.04 |  12.23 |               0.7  |
| normal         |          11.9  |     6.05 |         -3.58 |  13.62 |               0.88 |
| uniform        |          11.95 |     5.98 |         -3.38 |  13.57 |               1.04 |

GNN-Rollout gegen MWR-Rollout:

| distribution   |   win |   tie |   loss |
|:---------------|------:|------:|-------:|
| bimodal        |     7 |     0 |      3 |
| lognormal      |     4 |     0 |      6 |
| normal         |     3 |     1 |      6 |
| uniform        |     3 |     0 |      7 |

Die Bimodal-Teilgruppe zeigt einen möglichen Vorteil der GNN-Kandidatenwahl. Die Teilgruppe ist explorativ; keine allgemeine Überlegenheit und kein Nachweis eines spezifischen kausalen Mechanismus. Die Auswertung der Lower-Bound-Lücke bei Verteilungswechsel erfordert die Instanzmetriken aus 07.1.

## 4. Module 07.2 – Production Structure Generalization

| Gruppe | Variation | Größen |
|---|---|---|
| A | 20 Maschinen konstant | 5×20, 10×20, 20×20, 30×20, 50×20 |
| B | 20 Jobs konstant | 20×5, 20×10, 20×20, 20×30, 20×50 |
| C | J/M = 1 | 5×5, 10×10, 20×20, 30×30, 50×50 |

13 Strukturen, fünf Seeds, sieben Methoden, eine Wiederholung: 455 Läufe. Status: {'FEASIBLE': 455}. Valid/Complete gemäß CSV: 455/455. 20/20 gemeinsame Instanz-Hashes mit Module 06.2 stimmen bei der nachträglichen Prüfung überein. Die ursprüngliche Konfiguration hatte keine Referenz-CSV gesetzt. Keine unabhängige Revalidierung der vollständigen Zeitpläne.

Jeder Job besucht jede Maschine genau einmal; Bearbeitungszeiten gleichverteilt 1–99. Unterschiedliche Größen mit gleichem Seed erzeugen keine identischen Produktionsdaten. Maschinenanzahl und Routenkette ändern sich gemeinsam. Graphknoten: JM+M; gerichtete Kanten: J(M−1)+2JM ohne Self-loops. Maschinenknoten haben J eingehende und J ausgehende Kanten.

## 5. Ergebnisse 07.2

Mittlere Makespan aus den Rohdaten:

| size   |   fddmwr |   gnn_delta_0 |   gnn_nd_top3 |   gnn_unrestricted |   mwr_nd_top3 |   nondelay_fddmwr |   nondelay_mwr |
|:-------|---------:|--------------:|--------------:|-------------------:|--------------:|------------------:|---------------:|
| 10x10  |   1035   |        1020.2 |         917.8 |              986.4 |         917   |             968.4 |          973.8 |
| 10x20  |   1550.4 |        1587.2 |        1423   |             1556   |        1478.2 |            1462.8 |         1515   |
| 20x10  |   1577.6 |        1522.6 |        1375.6 |             1566   |        1370.6 |            1468   |         1434.6 |
| 20x20  |   2146.4 |        1959.4 |        1805.8 |             2073.4 |        1787.2 |            1930.2 |         1889.2 |
| 20x30  |   2617.4 |        2469.2 |        2258.4 |             2673.2 |        2273.4 |            2412.6 |         2371   |
| 20x5   |   1360   |        1195.2 |        1179.8 |             1202.6 |        1176.6 |            1199.8 |         1199.8 |
| 20x50  |   3532.4 |        3547.2 |        3267.6 |             4320.6 |        3267.4 |            3412.6 |         3391.8 |
| 30x20  |   2694.2 |        2485   |        2263.2 |             2703.2 |        2270.2 |            2403   |         2370.6 |
| 30x30  |   3211   |        3033.2 |        2711   |             3413.8 |        2686.8 |            2860.2 |         2834   |
| 50x20  |   3853.8 |        3494.8 |        3302.6 |             3766.8 |        3293.6 |            3390   |         3390.6 |
| 50x50  |   5387   |        5030   |        4481.6 |             7185.6 |        4482   |            4680.6 |         4622.4 |
| 5x20   |   1235   |        1217.8 |        1192.6 |             1398.4 |        1201.6 |            1205.4 |         1214.8 |
| 5x5    |    476.4 |         437.6 |         398.2 |              446.6 |         399.4 |             430.6 |          412.6 |

Relative Lücken und Verbesserungen (arithmetisches Mittel gepaarter Prozentwerte):

| size   |   gap_original |   gap_nd |   gap_rollout |   gain |   relative_rollout |
|:-------|---------------:|---------:|--------------:|-------:|-------------------:|
| 10x10  |           5.49 |     8.94 |         -1.89 |   6.98 |               0.05 |
| 10x20  |           8.35 |    10.78 |         -0.79 |   8.43 |              -3.68 |
| 20x10  |           9.37 |     6.39 |         -3.8  |  11.75 |               0.39 |
| 20x20  |           9.97 |     3.9  |         -4.27 |  12.91 |               1.05 |
| 20x30  |          13.19 |     4.59 |         -4.3  |  15.32 |              -0.65 |
| 20x5   |           0.13 |    -0.42 |         -1.62 |   1.7  |               0.26 |
| 20x50  |          28.3  |     5.3  |         -3.01 |  24.24 |               0.01 |
| 30x20  |          14.66 |     5.46 |         -3.98 |  16.15 |              -0.32 |
| 30x30  |          21.04 |     7.51 |         -3.96 |  20.45 |               0.91 |
| 50x20  |          11.52 |     3.45 |         -2.24 |  12.32 |               0.29 |
| 50x50  |          55.9  |     9.08 |         -2.78 |  37.48 |               0.01 |
| 5x20   |          16.58 |     1.33 |         -0.66 |  14.7  |              -0.66 |
| 5x5    |          10.03 |     7.53 |         -1.8  |  10.62 |              -0.27 |

GNN-Rollout gegen MWR-Rollout:

| size   |   win |   tie |   loss |
|:-------|------:|------:|-------:|
| 10x10  |     1 |     3 |      1 |
| 10x20  |     3 |     2 |      0 |
| 20x10  |     2 |     1 |      2 |
| 20x20  |     2 |     0 |      3 |
| 20x30  |     4 |     0 |      1 |
| 20x5   |     0 |     4 |      1 |
| 20x50  |     2 |     0 |      3 |
| 30x20  |     4 |     0 |      1 |
| 30x30  |     1 |     0 |      4 |
| 50x20  |     2 |     0 |      3 |
| 50x50  |     3 |     0 |      2 |
| 5x20   |     1 |     4 |      0 |
| 5x5    |     1 |     4 |      0 |

Mittlere Laufzeiten in ms:

| size   |   fddmwr |   gnn_delta_0 |   gnn_nd_top3 |   gnn_unrestricted |   mwr_nd_top3 |   nondelay_fddmwr |   nondelay_mwr |
|:-------|---------:|--------------:|--------------:|-------------------:|--------------:|------------------:|---------------:|
| 10x10  |     1.47 |         84.28 |         96.74 |              84.86 |         28.23 |              1.29 |           1.29 |
| 10x20  |     3.4  |        169.01 |        212.98 |             175.26 |         53.33 |              2.72 |           2.55 |
| 20x10  |     4.39 |        175.77 |        306.06 |             187.31 |        142.63 |              3.67 |           3.43 |
| 20x20  |    11.81 |        486.41 |        851.78 |             502.04 |        398.03 |              8.06 |           7.59 |
| 20x30  |    21.62 |        990.09 |       1686.58 |             975.51 |        782.83 |             14.03 |          14.11 |
| 20x5   |     1.98 |         74.11 |        118.06 |              78.09 |         49.41 |              1.79 |           1.81 |
| 20x50  |    51.58 |       2626.84 |       4499.04 |            2649.37 |       1854.66 |             33.06 |          32.05 |
| 30x20  |    25.57 |        984.41 |       2492.83 |             985.01 |       1577.37 |             17.37 |          17.02 |
| 30x30  |    56.43 |       2457.78 |       5984.13 |            2517.2  |       3314.59 |             35.1  |          33.69 |
| 50x20  |    74.45 |       2569.27 |      11366.5  |            2554.65 |       8732.93 |             46.21 |          45.41 |
| 50x50  |   340.6  |      15987.8  |      60015.2  |           16747.7  |      42100.6  |            200.45 |         201.29 |
| 5x20   |     1.05 |         73.33 |         79.05 |              76.02 |         15.95 |              1.2  |           0.87 |
| 5x5    |     0.33 |         24.97 |         29.7  |              24.6  |         11.56 |              0.38 |           0.37 |

### 5.1 Interpretation

Die ursprüngliche Strategie verschlechtert sich insbesondere bei großen quadratischen Instanzen. Bei 50×50 reduzieren Non-delay und Rollout die Makespan erheblich, ohne die Modellgewichte zu ändern. Non-delay allein ist nicht immer vorteilhaft. Die Kombination ist in den untersuchten Strukturen robuster, doch der Vergleich mit MWR-Rollout zeigt keinen stabilen allgemeinen GNN-Vorteil. Unterschiede der Graphaggregation und längere Abhängigkeitsketten sind mögliche Erklärungen, keine bewiesenen Ursachen. GIN-Embedding-Analysen und kontrollierte Ablationen wären nötig. Globale Pooling- und Lower-Bound-Features berücksichtigen bereits zusätzliche Informationen jenseits der lokalen Kanten.

### 5.2 Industrielle Bedeutung

Die vollständige Rollout-Laufzeit wächst stark mit der Instanzgröße. Sie ist nicht gleich der einzelnen Online-Entscheidungslatenz. Ein Zeitbudget, selektive Suche oder Distillation sind sinnvolle weitere Forschungsrichtungen. Die reine MWR-Rollout-Implementierung verwendet derzeit Teile der gemeinsamen GNN-Umgebung.

## 6. Reproduktion und Ergebnisverwaltung

```bash
cd ~/projects/industrial-ai-scheduling
PY=external/unified-graph-rl-jssp/.venv/bin/python
$PY experiments/generalization/01_benchmark_processing_time_distributions.py --seeds 42
$PY experiments/generalization/01_benchmark_processing_time_distributions.py
$PY experiments/generalization/02_benchmark_production_structures.py --sizes 5x20 20x5 20x20 --seeds 42
$PY experiments/generalization/02_benchmark_production_structures.py
```

Option `--no-rollout` für den Strukturbenchmark. Ergebnisse in `results/generalization/processing_time_distributions/<timestamp>/` bzw. `results/generalization/production_structures/<timestamp>/`. Resume/Status mit `--output-dir` und denselben ursprünglichen Parametern. Rohdaten, Instanzdateien und Konfiguration getrennt archivieren; absolute lokale Pfade vor öffentlicher Veröffentlichung prüfen.

## 7. Gesamtfazit und nächste Schritte

Training-free improvement of structural generalization through rule-guided action masking and rollout search: Die eingefrorene GNN-Strategie wird durch zusätzliche Entscheidungslogik verbessert. Das ist nicht gleichbedeutend mit einer verbesserten trainierten Repräsentation oder allgemeiner Überlegenheit gegenüber klassischen Verfahren. Fünf bzw. zehn Seeds, synthetische Daten und Einzelzeitmessungen begrenzen die Aussagekraft. Die beiden Experimente sind keine stochastische Produktionsausführung. Module 08 trennt nominale und tatsächliche Bearbeitungszeiten, prüft feste Maschinenreihenfolgen mit gemeinsamen Zufallsszenarien und misst Makespan, P95 und CVaR. Eine spätere JobShopLab-Integration erfordert explizite Zustands- und Aktionsadapter.

Quellen: Experiment 07.1 Konsolenlog, Experiment 07.2 Benchmark-CSV und Konfiguration, beide Generalisierungsskripte, [unified-graph-rl-jssp](https://github.com/proto-lab-ro/unified-graph-rl-jssp).
