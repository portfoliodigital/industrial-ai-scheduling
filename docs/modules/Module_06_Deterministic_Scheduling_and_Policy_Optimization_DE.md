# Module 06 – Deterministische Scheduling-Benchmarks und Strategieoptimierung

**Industrial AI Scheduling | Stand: 06.12.2026**

## 1. Ziel und Annahmen

Untersucht werden Lösungsqualität und Rechenzeit des vortrainierten 20×20-GNN im Vergleich zu klassischen Heuristiken und CP-SAT. Alle Aufträge, Maschinenrouten und Bearbeitungszeiten sind vorab bekannt; keine Ausfälle, keine dynamischen Aufträge, keine Unterbrechungen. Ziel ist die Minimierung der Makespan. Die Modellgewichte bleiben konstant. Module 05 optimiert die Ausführung; Module 06.4 und 06.5 verändern dagegen die Entscheidungspolitik.

## 2. Module 06.1 – Standardinstanzen

Acht FT/LA-Instanzen, 13 Methoden, drei Wiederholungen (312 geplante und laut Laufbericht abgeschlossene Läufe). Neun Heuristiken, CP-SAT mit 1 bzw. 5 Sekunden Budget, originale und optimierte GNN-Inferenz. Bekannte Optima dienen als Referenz, nicht als Ergebnis eines beliebigen zeitlimitierten Solverlaufs.

|      |   GNN |   Bekanntes Optimum |   Beste Heuristik |
|:-----|------:|--------------------:|------------------:|
| FT06 |    59 |                  55 |                59 |
| FT10 |  1209 |                 930 |              1074 |
| FT20 |  1489 |                1165 |              1267 |
| LA01 |   744 |                 666 |               735 |
| LA02 |   810 |                 655 |               817 |
| LA03 |   772 |                 597 |               672 |
| LA04 |   724 |                 590 |               711 |
| LA05 |   593 |                 593 |               593 |

Die Tabelle stammt aus dem dokumentierten früheren Laufbericht; die vollständige Standardinstanz-CSV liegt hier nicht vor und wurde nicht erneut geprüft. GNN ist nicht durchgängig besser als klassische Regeln. Die optimierte Inferenz soll denselben Zeitplan liefern.

## 3. Module 06.2 – Skalierbarkeit

Sechs Größen (6×6 bis 50×50), Seeds 42–46, drei Wiederholungen, 13 Methoden. Zufällige Maschinenpermutation pro Job, ganzzahlige Bearbeitungszeiten 1–99. CP-SAT mit einem Worker, GNN mit einem Thread. CSV: 1170 Zeilen, Statusverteilung: {'FEASIBLE': 1088, 'OPTIMAL': 56, 'UNKNOWN': 26}. 90/90 gepaarte GNN-Läufe stimmen in Sequenz-Hash, Zeitplan-Hash und Makespan überein. Hash-Gleichheit ist keine unabhängige Validierung sämtlicher Zeitpläne.

Mittelwerte der instanzweisen Mediane:

| size   |   gnn_original |   gnn_optimized |   nondelay_mwr |   best_heuristic |   relative_gap |
|:-------|---------------:|----------------:|---------------:|-----------------:|---------------:|
| 10x10  |          986.4 |           986.4 |          973.8 |            937   |           5.49 |
| 15x15  |         1545.2 |          1545.2 |         1411   |           1403.6 |          10.03 |
| 20x20  |         2073.4 |          2073.4 |         1889.2 |           1887.6 |           9.97 |
| 30x20  |         2703.2 |          2703.2 |         2370.6 |           2357.4 |          14.66 |
| 50x50  |         7185.6 |          7185.6 |         4622.4 |           4610.6 |          55.9  |
| 6x6    |          570.6 |           570.6 |          544   |            506.2 |          13.14 |

Rechenzeit in ms (Mittelwert der instanzweisen Mediane):

| size   |   cp_sat_1s |   cp_sat_5s |   gnn_optimized |   gnn_original |   nondelay_mwr |
|:-------|------------:|------------:|----------------:|---------------:|---------------:|
| 10x10  |      536.53 |      562.97 |           84.33 |         189.72 |           1.11 |
| 15x15  |     1013.02 |     2996.85 |          232.08 |         533.73 |           3.63 |
| 20x20  |     1020.67 |     1873.2  |          565.76 |        1248.4  |           9.15 |
| 30x20  |      964.58 |     1074.86 |         1083.36 |        2508.97 |          20.16 |
| 50x50  |     1094.57 |     2417.5  |        20716.9  |       47542.9  |         235.44 |
| 6x6    |       16.24 |       14.44 |           30.59 |          61.67 |           0.44 |

CP-SAT: UNKNOWN ist kein zulässiger Zeitplan. Bei einzelnen Läufen bestehen auffällige Unterschiede zwischen interner Solverzeit und äußerer Laufzeit. Keine Aussage über die Ursache ohne Diagnose; keine Gleichsetzung mit einem bewiesenen Optimum.

## 4. Module 06.3 – Quality–Runtime Trade-off

Für Instanz i: relative Heuristiklücke = 100 × (C_GNN / C_bestH − 1). BestH ist das instanzweise Minimum der neun Einzelheuristiken, also ein nachträglicher Vergleichsmaßstab, nicht eine kostenlose Einzelentscheidung. Pareto-Dominanz verlangt mindestens gleich gute Qualität und Laufzeit und eine strikte Verbesserung in mindestens einer Dimension. Mittelwert-Paretofronten ersetzen keine instanzweise Analyse. Der beobachtete Anstieg der Lücke bei 50×50 motiviert die folgenden Strategien.

## 5. Module 06.4 – Rule-guided Action Mask

Der legale nächste Schritt eines Jobs hat frühesten Start EST = max(JobReady, MachineReady). Die zusätzliche Regel erlaubt nur Aktionen mit EST ≤ min(EST) + δ. δ=0 entspricht strikter Non-delay-Auswahl; δ=∞ lässt alle ursprünglich legalen Aktionen zu. Der GIN-Encoder verarbeitet weiterhin den vollständigen Graphen. Nur die Kandidatenwahl wird eingeschränkt. Die Gewichte bleiben unverändert. Die Regel kann ungünstige Leerlaufentscheidungen vermeiden, schließt aber auch potenziell nützliche Warteentscheidungen aus.

20×20, fünf Seeds, drei Wiederholungen, neun Methoden, 135 Logeinträge. Mittlere Makespan und mittlere instanzweise Medianlaufzeit:

| method           |   makespan |   runtime_ms |
|:-----------------|-----------:|-------------:|
| gnn_delta_0      |     1959.4 |       509.19 |
| gnn_delta_10     |     2001.2 |       503.42 |
| gnn_delta_20     |     1961.6 |       503.95 |
| gnn_delta_5      |     2025.4 |       505.85 |
| gnn_delta_50     |     1977.6 |       502.4  |
| gnn_unrestricted |     2073.4 |       495.58 |
| nondelay_fddmwr  |     1930.2 |         7.82 |
| nondelay_mwr     |     1889.2 |         7.65 |
| nondelay_spt     |     2061.8 |         7.01 |

Die strikte Maske verbessert die ursprüngliche GNN-Strategie, erreicht aber nicht durchgehend die beste Einzelheuristik. δ=0 und δ=20 sind explorativ ausgewählte Einstellungen, keine unabhängig optimierten Hyperparameter.

## 6. Module 06.5 – Top-K Rollout

Die GNN- oder MWR-Bewertung erzeugt K Kandidaten. Für jeden Kandidaten wird der aktuelle partielle Zeitplan virtuell fortgeschrieben. Die verbleibenden Operationen werden mit Non-delay MWR vervollständigt (EST, absteigender Restaufwand, Job-ID). Die Aktion mit minimaler prognostizierter Makespan wird übernommen; danach erfolgt die nächste Entscheidung. Nur mutable Zustände (Jobpositionen, Job- und Maschinenbereitschaft) werden kopiert, Routen bleiben unverändert.

```python
rank = (max(job_ready[j], machine_ready[m]), -remaining_work[j], j)
```

Dies ist deterministische Lookahead-Suche, keine stochastische Ausführung und kein neues Training. K=1 verwendet die direkte Auswahl; bei nur einem Kandidaten ist kein Rollout nötig. Eine größere Kandidatenmenge garantiert keine monoton bessere endgültige Strategie.

60 Läufe, fünf Seeds, eine Wiederholung. Makespan aus dem bereitgestellten Konsolenprotokoll:

|                  |   42 |   43 |   44 |   45 |   46 |   Mean |
|:-----------------|-----:|-----:|-----:|-----:|-----:|-------:|
| gnn_unrestricted | 2041 | 2113 | 2085 | 2011 | 2117 | 2073.4 |
| gnn_delta_0      | 1864 | 2075 | 1946 | 2000 | 1912 | 1959.4 |
| gnn_delta_20     | 1934 | 1983 | 2020 | 1932 | 1939 | 1961.6 |
| gnn_top2         | 1920 | 1995 | 1995 | 1835 | 2016 | 1952.2 |
| gnn_top3         | 1836 | 1946 | 1888 | 1827 | 1916 | 1882.6 |
| gnn_nd_top2      | 1730 | 1841 | 1869 | 1791 | 1901 | 1826.4 |
| gnn_nd_top3      | 1734 | 1841 | 1874 | 1751 | 1829 | 1805.8 |
| mwr_nd_top2      | 1756 | 1856 | 1873 | 1750 | 1831 | 1813.2 |
| mwr_nd_top3      | 1693 | 1823 | 1834 | 1756 | 1830 | 1787.2 |
| nondelay_mwr     | 1843 | 1980 | 1983 | 1802 | 1838 | 1889.2 |
| nondelay_fddmwr  | 1837 | 1978 | 2020 | 1836 | 1980 | 1930.2 |
| nondelay_spt     | 2088 | 2099 | 1984 | 1999 | 2139 | 2061.8 |

ND-GNN Top-3 verbessert die Originalstrategie deutlich und schlägt die drei Einzelheuristiken in allen fünf Instanzen. MWR Top-3 erzielt jedoch eine niedrigere mittlere Makespan. Damit ist der Mehrwert der GNN-Kandidatenwahl nicht allgemein nachgewiesen. Die einzelne Laufzeitmessung ist explorativ; der MWR-Rollout enthält gemeinsame Framework-Initialisierung.

## 7. Reproduktion

```bash
cd ~/projects/industrial-ai-scheduling
PY=external/unified-graph-rl-jssp/.venv/bin/python
$PY experiments/benchmark/01_benchmark_standard_instances.py
$PY experiments/benchmark/02_benchmark_scalability.py
$PY experiments/benchmark/03_analyze_quality_runtime.py
$PY experiments/benchmark/04_benchmark_nondelay_gnn.py
$PY experiments/benchmark/05_benchmark_rollout_gnn.py
```

Die Benchmarkskripte 02, 04 und 05 unterstützen Resume/Status mit ursprünglichen Argumenten und konkretem Ausgabeverzeichnis. Die bestehenden Ergebnisse nicht überschreiben. Achtung: Version 05 verwendet tatsächlich `results/benchmark/nondelay_gnn/` als Standardpfad; nicht mit Experiment 04 verwechseln. Module 06.6 (Portfolio) und 06.7 (Zeitbudget) wurden noch nicht als eigenständige Benchmarks abgeschlossen.

## 8. Fazit und Grenzen

Die Kombination von regelbasierter Kandidatenfilterung und vorausschauender Suche verbessert die eingefrorene GNN-Strategie ohne Training. Der faire Vergleich mit derselben Suche und heuristischer Kandidatenwahl bleibt entscheidend. Nur synthetische deterministische Planung; wenige unabhängige Seeds; keine realen Fabrikdaten. Die Logdaten für 06.4/06.5 erlauben keine unabhängige Prüfung aller Validitäts- und Hash-Felder. Module 07 untersucht die Generalisierung dieser Strategien.

Quellen: lokale Experimentprotokolle, Benchmark-CSV und Skripte 01–05; [unified-graph-rl-jssp](https://github.com/proto-lab-ro/unified-graph-rl-jssp).
