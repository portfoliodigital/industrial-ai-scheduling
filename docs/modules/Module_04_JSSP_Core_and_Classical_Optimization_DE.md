# Module 04 – JSSP Core und klassische Optimierung

## Industrial AI Scheduling

**Themenbereich:** Job-Shop Scheduling, Zustandsmodell, Dispatching-Regeln, Constraint Programming und experimentelle Evaluation  
**Stand:** 04.12.2026

## 1. Zielsetzung

Aufbauend auf der Entwicklungsumgebung (Module 01), der Versionsverwaltung (Module 02) und der Produktionssimulation mit JobShopLab (Module 03) untersucht dieses Modul die mathematische Planung eines Job-Shop-Systems. Ziel ist eine reproduzierbare klassische Referenz für die anschließende Evaluation gelernter Scheduling-Strategien.

- Datenmodell und Randbedingungen des Job-Shop Scheduling Problem (JSSP) verstehen.
- Einen Schedule schrittweise aufbauen und die Zustandsübergänge untersuchen.
- Neun vorhandene Dispatching-Verfahren ausführen und validieren.
- CP-SAT als mathematischen Optimierer untersuchen.
- Statische Gantt-Diagramme und Animationen mit der vorhandenen Bibliothek erzeugen.
- Lösungsqualität, Laufzeit und Skalierbarkeit anhand gemeinsamer Instanzen vergleichen.
- Grenzen der Messungen und offene technische Fragen dokumentieren.

## 2. Externe Forschungssoftware und Entwicklungsumgebung

Repository: https://github.com/proto-lab-ro/unified-graph-rl-jssp

Die Forschungssoftware verbleibt unter `external/unified-graph-rl-jssp/`. Eigene Experimente werden außerhalb dieses Repositorys unter `experiments/jssp_core/` gepflegt. Die Untersuchung basiert auf dem bereitgestellten Quellcode und den lokal protokollierten Experimenten.

### 2.1 Installation

```bash
cd ~/projects/industrial-ai-scheduling/external/unified-graph-rl-jssp
uv sync --locked --python 3.12.16
uv run --no-sync python -c "import jssp_core, jssp_gnn; print(jssp_core.__file__); print(jssp_gnn.__file__)"
uv run --no-sync python -c "from importlib.metadata import version; print(version('ortools')); print(version('torchrl'))"
```

| Komponente | Beobachtete Konfiguration |
|---|---|
| Betriebssystem | Ubuntu 22.04 unter WSL2 |
| Python | 3.12.16 |
| uv | 0.13.12 |
| PyTorch | 2.7.1+cu126 |
| PyTorch Geometric | 2.6.1 |
| TorchRL / TensorDict | 0.10.0 / 0.10.0 |
| OR-Tools | 9.14.6206 |
| Gymnasium | 1.2.0 |
| DuckDB | 1.4.3 |
| CUDA | Nicht verfügbar; CPU-Ausführung |

Die Paketversion von TorchRL wird über `importlib.metadata.version()` ermittelt, da die Modulangabe `__version__` in dieser Installation keinen zuverlässigen Versionswert lieferte.

### 2.2 Versionsnachweis

```bash
cd ~/projects/industrial-ai-scheduling
git -C external/unified-graph-rl-jssp rev-parse HEAD
git -C external/unified-graph-rl-jssp status --short
```

Die tatsächliche Revision ist in `docs/architecture/External_Repository_Versions.md` zu erfassen. Ein nicht vorliegender Commit-Hash wird nicht ergänzt.

### 2.3 Visual Studio Code

Interpreter: `external/unified-graph-rl-jssp/.venv/bin/python`.

Ein zusätzlicher Eintrag in der bestehenden `.vscode/launch.json` erlaubt die Ausführung der jeweils geöffneten Python-Datei:

```json
{
  "name": "JSSP Core and GNN: Run Current File",
  "type": "debugpy",
  "request": "launch",
  "program": "${file}",
  "python": "${workspaceFolder}/external/unified-graph-rl-jssp/.venv/bin/python",
  "cwd": "${workspaceFolder}/external/unified-graph-rl-jssp",
  "console": "integratedTerminal",
  "justMyCode": false
}
```

F5 startet den Debugger, F10 führt die nächste Zeile aus, F11 wechselt in einen Funktionsaufruf. Der Debugger wurde für die Untersuchung der Schedule-Zustände verwendet. Laufzeitmessungen sollten dagegen ohne Debugger erfolgen.

## 3. Architektur des Frameworks

| Quellpfad unter `src/jssp_core/` | Funktion |
|---|---|
| `instances/jssp.py` | Instanzen, Parser, Generatoren, Validierung und Untergrenze |
| `instances/generators.py` | Wiederverwendbare Instanzgeneratoren |
| `models/operation.py` | Operationsdaten |
| `schedule/jssp.py` | Planungszustand, Zustandsübergänge und Auswertung |
| `solver/base.py` | Gemeinsame Solver-Schnittstellen |
| `solver/heuristics.py` | Dispatching-Regeln und NonDelay-Wrapper |
| `solver/optimal.py` | OR-Tools CP-SAT |
| `environments/jssp.py` | Gymnasium-Umgebung und Aktionsraum |
| `observation_providers/jssp.py` | Beobachtungsrepräsentationen |
| `vizualisation.py` | Gantt-Diagramme und Animationen |
| `benchmark/runner.py` | Benchmark-Verwaltung mit ResultSink |

```mermaid
flowchart TD
    I[JSSPInstance] --> H[Heuristic solver]
    I --> C[CP-SAT model]
    I --> G[Learned policy - next module]
    H --> S[Schedule]
    C --> S
    G --> S
    S --> V[Validation and metrics]
    S --> P[Gantt visualization]
    V --> B[CSV benchmark]
```

Die vorhandenen Instanz- und Solver-Implementierungen werden wiederverwendet. Eigene Programme übernehmen Versuchssteuerung, Messung und Dokumentation; ein erneuter Aufbau bereits vorhandener Algorithmen ist nicht erforderlich.

## 4. Experiment 01 – Instanz und mathematisches Modell

Datei: `experiments/jssp_core/01_inspect_instance.py`

Eine Instanz besteht aus Jobs, deren Operationen jeweils durch ein Tupel `(machine, duration)` beschrieben werden. `JSSPInstance` ist eine von `list` abgeleitete Klasse. Maschinen- und Job-Indizes beginnen bei null.

### 4.1 FT06

| Job | O0 | O1 | O2 | O3 | O4 | O5 | Arbeitslast |
|---|---|---|---|---|---|---|---:|
| J0 | (2,1) | (0,3) | (1,6) | (3,7) | (5,3) | (4,6) | 26 |
| J1 | (1,8) | (2,5) | (4,10) | (5,10) | (0,10) | (3,4) | 47 |
| J2 | (2,5) | (3,4) | (5,8) | (0,9) | (1,1) | (4,7) | 34 |
| J3 | (1,5) | (0,5) | (2,5) | (3,3) | (4,8) | (5,9) | 35 |
| J4 | (2,9) | (1,3) | (4,5) | (5,4) | (0,3) | (3,1) | 25 |
| J5 | (1,3) | (3,3) | (5,9) | (0,10) | (4,4) | (2,1) | 30 |

```python
from jssp_core.instances.jssp import (
    get_ft06_instance, get_instance_info, validate_instance,
)

instance = get_ft06_instance()
print(get_instance_info(instance))
print(validate_instance(instance))
print(instance.get_lower_bound())
print(instance.get_hash())
```

Beobachtet: 6 Jobs, 6 Maschinen, 36 Operationen, Gesamtarbeitslast 197, mittlere Bearbeitungsdauer 5,4722, gültige Instanz. Maschinenlasten: `[40, 26, 26, 22, 40, 43]`. Instanz-Hash: `8b0ec61780c80f13d4b34005674104ce`.

### 4.2 Zielfunktion und Nebenbedingungen

Für Operation $(j,k)$ mit Bearbeitungszeit $p_{jk}$ gelten:

$$E_{jk}=S_{jk}+p_{jk}$$

$$S_{j,k+1}\ge E_{jk}$$

Operationen auf derselben Maschine dürfen sich zeitlich nicht überschneiden. Das Ziel ist die Minimierung des Makespan:

$$\min C_{\max},\qquad C_{\max}=\max_{j,k} E_{jk}.$$

Eine einfache gültige Untergrenze ist das Maximum aus längster Job-Kette und größter Maschinenarbeitslast:

$$LB=\max\left(\max_j\sum_k p_{jk},\;\max_m\sum_{(j,k):m_{jk}=m}p_{jk}\right).$$

FT06: $LB=47$, sichere serielle Obergrenze $H=197$, bekannter Optimalwert $C^*=55$. Eine Untergrenze ist nicht automatisch ein erreichbarer Schedule.

## 5. Experiment 02 – Schedule und Zustandsübergänge

Datei: `experiments/jssp_core/02_inspect_schedule.py`

```python
from jssp_core.instances.jssp import get_ft06_instance
from jssp_core.schedule.jssp import Schedule

schedule = Schedule(get_ft06_instance())
for job_id in [0, 0, 2, 1, 0, 2]:
    operation = schedule.get_next_operation_info(job_id)
    start = schedule.get_earliest_start_time(job_id, operation.op_id)
    assert schedule.schedule_job(job_id)
    print(operation, start, schedule.get_makespan())
```

### 5.1 Zustandsvariablen

| Attribut | Bedeutung |
|---|---|
| `instance` | Unveränderter Planungsauftrag |
| `scheduled` | Zuordnung (Job, Operation) zu geplantem Start |
| `job_next_op` | Index der nächsten noch nicht eingeplanten Operation |
| `job_ready_time` | Geplantes Ende der zuletzt eingeplanten Job-Operation |
| `machine_ready_time` | Geplantes Ende der zuletzt zugewiesenen Maschinenarbeit |
| `eligible_operations` | Kennzeichnung zulässiger nächster Operationen |

Die Zustandsentwicklung kann als $x_{k+1}=f(x_k,a_k)$ beschrieben werden. Der Index $k$ bezeichnet eine Planungsentscheidung, nicht die physikalische Produktionszeit. Bei der untersuchten Schedule-Konstruktion gilt für den frühesten Start das Maximum aus Job- und Maschinenbereitschaft.

### 5.2 Beobachteter Ablauf

| Schritt | Operation | Maschine | Start | Ende | Partieller Makespan |
|---:|---|---:|---:|---:|---:|
| 1 | J0O0 | 2 | 0 | 1 | 1 |
| 2 | J0O1 | 0 | 1 | 4 | 4 |
| 3 | J2O0 | 2 | 1 | 6 | 6 |
| 4 | J1O0 | 1 | 0 | 8 | 8 |
| 5 | J0O2 | 1 | 8 | 14 | 14 |
| 6 | J2O1 | 3 | 6 | 10 | 14 |

Endzustand nach sechs Entscheidungen:

```text
job_next_op = [3, 1, 2, 0, 0, 0]
job_ready_time = [14.0, 8.0, 10.0, 0.0, 0.0, 0.0]
machine_ready_time = {2: 6.0, 0: 4.0, 1: 14.0, 3: 10.0}
Scheduled operations: 6
Remaining operations: 30
Complete: False
```

Schritt 4 plant eine Operation mit Startzeit 0, obwohl vorher bereits Operationen mit späteren Startzeiten eingeplant wurden. Planungsreihenfolge und chronologische Ausführungsreihenfolge sind daher verschieden.

### 5.3 Aktionsraum und Validierung

Die Umgebung unterstützt abhängig von `job_selector_type` einen Job-Aktionsraum (`Discrete(num_jobs)`) oder einen Operations-Aktionsraum (`Discrete(num_operations)`). FT06 hat damit 6 bzw. 36 mögliche Indizes. Masken schränken die Auswahl auf zulässige nächste Operationen ein. Nach den sechs Schritten sind die Operationsindizes 3, 7, 14, 18, 24 und 30 zulässig.

`is_complete()` prüft die Vollständigkeit; `validate_schedule()` prüft die Einhaltung der Planungsbedingungen. Beide Prüfungen sind erforderlich.

**Abgrenzung zu Module 03:** JobShopLab untersucht eine ereignisbasierte Ausführung. Der hier verwendete Schedule konstruiert einen statischen Plan. Eingeplant bedeutet nicht physikalisch abgeschlossen.

## 6. Experiment 03 – Klassische Dispatching-Regeln

Datei: `experiments/jssp_core/03_run_heuristics.py`

| Solver | Regel |
|---|---|
| SPT | Kürzeste nächste Bearbeitungszeit |
| MWR | Größte verbleibende Job-Arbeitslast |
| FDD/MWR | Minimiert $(EST+W)/(W+10^{-9})$ gemäß Quellcode |
| MOR | Größte Anzahl verbleibender Operationen |
| EST | Frühester möglicher Start |
| Random | Zufällige Auswahl eines zulässigen Jobs |
| NonDelay SPT | SPT nach Filterung auf minimalen EST |
| NonDelay MWR | MWR nach Filterung auf minimalen EST |
| NonDelay FDD/MWR | FDD/MWR nach Filterung auf minimalen EST |

`job_heuristic_factory()` erzeugt das passende Solver-Objekt. `solve()` konstruiert den Schedule über wiederholte `step()`- und `schedule_job()`-Aufrufe. Die unterschiedlichen Implementierungen von `step()` illustrieren Polymorphie. Der NonDelay-Wrapper filtert die zulässigen Operationen auf die kleinste früheste Startzeit, bevor die Basisregel angewendet wird. Dies garantiert keine globale Optimalität.

```python
from time import perf_counter
from jssp_core.instances.jssp import get_ft06_instance
from jssp_core.solver.heuristics import job_heuristic_factory, heuristic_rng

instance = get_ft06_instance()
heuristic_rng.seed(42)
names = ["spt", "mwr", "fddmwr", "mor", "est", "random",
         "nondelay_spt", "nondelay_mwr", "nondelay_fddmwr"]
schedules = {}
for name in names:
    heuristic = job_heuristic_factory(name)
    t0 = perf_counter()
    schedule = heuristic.solve(instance)
    runtime_ms = 1000 * (perf_counter() - t0)
    assert schedule.is_complete() and schedule.validate_schedule()[0]
    schedules[name] = schedule
    print(name, schedule.get_makespan(), runtime_ms)
```

### 6.1 Gemessene FT06-Ergebnisse

| Solver | Makespan | Abstand zu 55 (%) | Laufzeit (ms) |
|---|---:|---:|---:|
| NonDelay FDD/MWR | 59 | 7,27 | 0,309 |
| FDD/MWR | 60 | 9,09 | 0,400 |
| MOR | 60 | 9,09 | 0,212 |
| NonDelay MWR | 61 | 10,91 | 0,285 |
| EST | 68 | 23,64 | 0,244 |
| MWR | 74 | 34,55 | 0,316 |
| Random | 86 | 56,36 | 0,216 |
| NonDelay SPT | 88 | 60,00 | 0,329 |
| SPT | 109 | 98,18 | 0,480 |

Alle neun Schedules waren vollständig und gültig. NonDelay verbessert in diesem Beispiel SPT um 19,27 %, MWR um 17,57 % und FDD/MWR um 1,67 % (bezogen auf die jeweilige Basisregel). Einzelmessungen sind keine stabilen Laufzeitschätzungen.

### 6.2 Gantt-Diagramme und Animationen

Die Originalbibliothek stellt beide Funktionen bereit. Die Schreibweise `vizualisation` ist der tatsächliche Modulname.

```python
from pathlib import Path
import matplotlib.pyplot as plt
from jssp_core.vizualisation import plot_gantt_chart, make_gantt_animation

root = Path(__file__).resolve().parents[2]
static = root / "figures/jssp_core/static"
animations = root / "figures/jssp_core/animations"
static.mkdir(parents=True, exist_ok=True)
animations.mkdir(parents=True, exist_ok=True)
for name, schedule in schedules.items():
    plot_gantt_chart(schedule, show=False,
                    path=str(static / f"ft06_{name}_gantt.png"))
    plt.close("all")
    animation = make_gantt_animation(
        schedule, interval=300, repeat=True, show=False,
        save_path=str(animations / f"ft06_{name}_animation.gif"))
    plt.close("all")
```

Ziel sind je neun PNG- und GIF-Dateien. Die Existenz sämtlicher lokalen Heuristikdateien wurde nicht separat nachgewiesen. Die CP-SAT-Exporte wurden durch das lokale Laufprotokoll bestätigt.

Die Animation ordnet Operationen nach geplanter Startzeit. Auch `get_action_sequence()` sortiert nach Startzeit; die Rückgabe ist daher nicht notwendigerweise die tatsächliche Entscheidungshistorie. Für diese muss die Auswahl bei jedem `step()` separat erfasst werden.

`get_machine_utilization()` gibt im untersuchten Quellcode `machine_ready_time` zurück, nicht die tatsächliche Auslastung. Diese wird stattdessen aus der Summe der Bearbeitungszeiten pro Maschine geteilt durch den Makespan berechnet. Bei durchgehend verfügbaren Maschinen gilt für den Mittelwert $U=197/(6C_{\max})$ bei FT06. SPT: 30,12 %, NonDelay FDD/MWR: 55,65 %, Optimum: 59,70 %.

## 7. Experiment 04 – CP-SAT-Optimierung

Datei: `experiments/jssp_core/04_run_cp_sat.py`

CP-SAT verbindet Constraint Programming, SAT-basierte Konfliktanalyse, diskrete Suchverfahren und unter anderem lineare Relaxierungen. Es wird keine trainierte Policy benötigt. Die Optimierung kann bei begrenzter Rechenzeit eine zulässige Lösung ohne Optimalitätsnachweis liefern.

### 7.1 Modellbildung im Originalcode

`JSSPOptimalSolver._build_model(horizon)` verwendet `CpModel`, `NewIntVar`, `NewIntervalVar`, `AddNoOverlap` und `Minimize`. Für FT06 ergibt sich:

| Modellbestandteil | Anzahl |
|---|---:|
| Start- und Endvariablen | 72 |
| Makespan-Variable | 1 |
| Intervalle | 36 |
| Job-Reihenfolgebedingungen | 30 |
| NoOverlap-Bedingungen | 6 |
| Makespan-Ungleichungen | 36 |

Der Horizont entspricht der Summe aller Bearbeitungszeiten. Die Endzeit ist über das Intervall mit der Startzeit verbunden. Die Makespan-Variable ist mindestens so groß wie jede Endzeit und wird minimiert. Nach der Suche überträgt `_extract_solution()` die Startzeiten direkt in ein `Schedule`-Objekt.

### 7.2 Ausführung und Solver-Status

```python
from time import perf_counter
from ortools.sat.python import cp_model
from jssp_core.instances.jssp import get_ft06_instance
from jssp_core.solver.optimal import JSSPOptimalSolver

instance = get_ft06_instance()
optimizer = JSSPOptimalSolver(time_limit_seconds=10)
t0 = perf_counter()
schedule, status = optimizer.solve_optimal(
    instance=instance, time_limit_seconds=10, verbose=True)
print("Runtime (ms):", 1000 * (perf_counter() - t0))
print("Status:", optimizer._get_status_string(status))
if schedule is not None:
    print("Makespan:", schedule.get_makespan())
    print("Proven optimal:", status == cp_model.OPTIMAL)
    print("Complete:", schedule.is_complete())
    print("Validation:", schedule.validate_schedule())
```

| Status | Bedeutung |
|---|---|
| OPTIMAL | Zulässige Lösung mit Optimalitätsnachweis (bei Standard-Optimalitätstoleranz) |
| FEASIBLE | Zulässige Lösung ohne vollständigen Optimalitätsnachweis |
| UNKNOWN | Keine zulässige Lösung und kein Unzulässigkeitsnachweis vor Abbruch |
| INFEASIBLE | Unzulässigkeit nachgewiesen |
| MODEL_INVALID | Ungültiges Modell |

`solve()` liefert nur den Schedule; `solve_optimal()` liefert zusätzlich den Status. Die Methode `step()` des CP-SAT-Wrappers berechnet beim ersten Aufruf einen vollständigen Plan, speichert dessen chronologische Aktionsfolge und gibt anschließend Job-Indizes zurück. Sie ist keine adaptive Online-Neuoptimierung.

### 7.3 FT06: beobachtetes Ergebnis

- Makespan: **55**, Abstand zum bekannten Optimalwert: 0 %.
- Laufzeit: **24,262 ms**.
- Vollständig: True; gültig: True; keine Verletzungen.
- Job-Endzeiten: `[55, 52, 37, 54, 53, 50]`.
- Maschinen-Endzeiten: `{2: 50, 0: 51, 1: 28, 3: 53, 5: 54, 4: 55}`.
- PNG und GIF wurden laut Ausführungsprotokoll erfolgreich gespeichert.

![FT06 CP-SAT](../../figures/jssp_core/static/ft06_cp_sat_gantt.png)

[Animation des CP-SAT-Plans](../../figures/jssp_core/animations/ft06_cp_sat_animation.gif)

Der erreichte Wert entspricht dem bekannten globalen Optimum. Der separat gepostete FT06-Protokollausschnitt enthält den Statuscode jedoch nicht; ein eigener Optimalitätsnachweis dieses Laufs wird deshalb nicht allein aus dem Ausschnitt abgeleitet. Gegenüber NonDelay FDD/MWR beträgt die Verbesserung des Makespan 6,78 %, bei etwa 78,5-facher gemessener Laufzeit.

## 8. Experiment 05 – Skalierbarkeitsbenchmark

Datei: `experiments/jssp_core/05_benchmark_solvers.py`

### 8.1 Versuchsdesign

| Jobs × Maschinen | Operationen | Instanzen |
|---|---:|---:|
| 6 × 6 | 36 | 5 |
| 10 × 10 | 100 | 5 |
| 15 × 15 | 225 | 5 |
| 20 × 20 | 400 | 5 |
| 30 × 20 | 600 | 5 |
| 50 × 50 | 2500 | 5 |

Seeds: 42, 43, 44, 45, 46. Bearbeitungszeiten: diskret gleichverteilt von 1 bis einschließlich 99. Pro Job erzeugt der Originalgenerator eine zufällige Maschinenpermutation. Jede Maschine wird einmal pro Job besucht.

Pro Instanz werden neun Heuristiken und zwei CP-SAT-Konfigurationen (1 s und 5 s) getestet. Insgesamt ergeben sich 30 Instanzen und 330 Solver-Läufe. Die CP-SAT-Budgets sind interne Suchzeitlimits, keine garantierten externen Deadline-Grenzen.

```python
import random
from copy import deepcopy
from jssp_core.instances.jssp import generate_random_jssp_instance

random.seed(42)
instance = generate_random_jssp_instance(
    num_jobs=20, num_machines=20,
    min_duration=1, max_duration=99)
instance_copy = deepcopy(instance)
```

Die Generatorfunktion besitzt keinen Seed-Parameter; sie verwendet das Python-Modul `random`. Für die Random-Heuristik wird der separate `heuristic_rng` gesetzt. Alle Solver einer Instanz erhalten denselben Ausgangsdatensatz, identifiziert durch `instance_id` und `instance_hash`.

### 8.2 Datenmanagement und Metriken

Die Versuchsschleife speichert nach jeder Ausführung eine CSV-Zeile und ruft `flush()` auf. Fehler werden getrennt von Solver-Statuswerten protokolliert. Eine erneute Ausführung überschreibt die bisherige CSV; automatische Wiederaufnahme ist nicht implementiert.

Die Laufzeitmessung mit `perf_counter()` umfasst den Solver-Aufruf; Kopieren der Instanz, Validierung und Visualisierung liegen außerhalb des Messintervalls. Bei CP-SAT gehört die Modellbildung im Solver-Aufruf dazu. Die ursprüngliche CP-SAT-Konfiguration verwendet die Standard-Worker-Auswahl.

$$Gap_{LB}=100\frac{C_{\max}-LB}{LB}$$

$$Gap_{BK}=100\frac{C_{\max}-C_{BK}}{C_{BK}}$$

$C_{BK}$ ist hier ausschließlich die beste gültige Lösung der verglichenen Läufe derselben Instanz, kein externer zertifizierter Bestwert. Wird ein zusätzlicher Solver aufgenommen, muss diese Referenz neu berechnet werden. Der LB-Gap ist nicht identisch mit der tatsächlichen Optimalitätslücke; bei erfolgreichem CP-SAT-Lauf kann selbst ein optimaler Schedule einen positiven LB-Gap aufweisen.

## 9. Experiment 06 – Statistische Auswertung und Visualisierung

Datei: `experiments/jssp_core/06_analyze_results.py`

Die Analyse liest `results/jssp_core/scalability_benchmark.csv`, prüft Duplikate und Instanz-Hashes, normalisiert boolesche Felder und aggregiert nach Problemgröße und Solver. Ungültige oder fehlende Schedules werden aus Qualitätsmetriken ausgeschlossen, aber in Status- und Laufzeitstatistiken berücksichtigt. Der Best-Known-Gap wird auf Instanzebene berechnet. Die Mittelwerte von relativen Gaps werden aus den einzelnen Instanz-Gaps gebildet, nicht aus dem Verhältnis aggregierter Mittelwerte.

```python
import pandas as pd

df = pd.read_csv("results/jssp_core/scalability_benchmark.csv")
print(df.shape)
print(df.groupby(["num_jobs", "num_machines", "solver"])
        ["makespan"].mean())
```

Der vollständige Analysecode verwendet zusätzlich NumPy und Matplotlib mit dem nichtinteraktiven Agg-Backend. Die Ausführung mit der bereitgestellten CSV erzeugte zwei Statistiktabellen und sieben Abbildungen. Die folgenden Werte wurden für dieses Dokument erneut direkt aus der Original-CSV aggregiert.

### 9.1 Datenintegrität

- 330 Zeilen und 22 Originalspalten; 30 Instanzen, 66 Gruppen nach Größe und Solver.
- 320 vollständige und gültige Schedules (96,97 %).
- 270 von 270 Heuristikläufen erfolgreich.
- 20 CP-SAT-Läufe mit OPTIMAL, 30 mit FEASIBLE, 10 mit UNKNOWN.
- Die 20 Optimalitätsnachweise betreffen zehn verschiedene Instanzen, da beide Zeitbudgets getestet wurden.

### 9.2 Mittlerer Makespan

| Solver | 6×6 | 10×10 | 15×15 | 20×20 | 30×20 | 50×50 |
|---|---:|---:|---:|---:|---:|---:|
| SPT | 1020,2 | 2630,8 | 6121,2 | 11138,0 | 16800,4 | 79230,8 |
| MWR | 646,8 | 1196,4 | 1801,8 | 2569,2 | 3205,8 | 6624,6 |
| FDD/MWR | 578,0 | 1035,0 | 1556,2 | 2146,4 | 2694,2 | 5387,0 |
| MOR | 584,2 | 1048,4 | 1760,8 | 2340,4 | 3013,6 | 6166,6 |
| EST | 612,2 | 1102,8 | 1588,4 | 2233,8 | 2923,6 | 5586,8 |
| Random | 832,4 | 1555,4 | 2554,8 | 3587,4 | 4596,8 | 9661,0 |
| ND-SPT | 544,6 | 1034,0 | 1468,4 | 2061,8 | 2653,0 | 4865,2 |
| ND-MWR | 544,0 | 973,8 | 1411,0 | 1889,2 | 2370,6 | 4622,4 |
| ND-FDD/MWR | 536,8 | 968,4 | 1434,0 | 1930,2 | 2403,0 | 4680,6 |
| CP-SAT 1 s | 480,8 | 847,2 | 1239,4 | 1763,0 | 2319,0 | — |
| CP-SAT 5 s | 480,8 | 847,2 | 1191,8 | 1696,6 | 2250,6 | — |

![Makespan-Vergleich](../../figures/jssp_core/benchmark/makespan_comparison.png)

### 9.3 Mittlere Laufzeit (ms)

| Solver | 6×6 | 10×10 | 15×15 | 20×20 | 30×20 | 50×50 |
|---|---:|---:|---:|---:|---:|---:|
| SPT | 0,216 | 0,955 | 2,575 | 7,229 | 13,830 | 190,176 |
| MWR | 0,261 | 1,398 | 4,649 | 13,388 | 29,361 | 332,675 |
| FDD/MWR | 0,326 | 1,764 | 5,668 | 16,602 | 31,798 | 367,596 |
| MOR | 0,183 | 0,919 | 2,686 | 7,830 | 14,000 | 178,031 |
| EST | 0,224 | 1,173 | 3,599 | 9,596 | 16,986 | 203,547 |
| Random | 0,190 | 0,900 | 2,325 | 6,182 | 12,594 | 164,353 |
| ND-SPT | 0,320 | 1,167 | 3,966 | 8,975 | 18,550 | 207,479 |
| ND-MWR | 0,351 | 1,284 | 4,974 | 9,350 | 19,990 | 224,300 |
| ND-FDD/MWR | 0,356 | 1,511 | 4,279 | 9,636 | 20,747 | 226,818 |
| CP-SAT 1 s | 19,844 | 306,709 | 947,337 | 1034,588 | 1086,548 | 1224,914 |
| CP-SAT 5 s | 19,180 | 263,250 | 4647,850 | 4370,219 | 4212,553 | 2039,314 |

![Laufzeitskalierung](../../figures/jssp_core/benchmark/runtime_scalability.png)

ND-FDD/MWR liefert bei 6×6 und 10×10 den kleinsten mittleren Makespan unter den Heuristiken; ND-MWR bei den vier größeren Problemklassen. Die 50×50-Heuristiken bleiben in diesem Versuch unter einer mittleren Laufzeit von 0,4 s. Die CP-SAT-Laufzeiten bei 50×50 beziehen sich auf erfolglose Versuche und dürfen nicht als Zeit bis zur Lösung interpretiert werden.

### 9.4 CP-SAT-Status und Vergleich bei 20×20

| Größe | OPTIMAL | FEASIBLE | UNKNOWN |
|---|---:|---:|---:|
| 6×6 | 10 | 0 | 0 |
| 10×10 | 10 | 0 | 0 |
| 15×15 | 0 | 10 | 0 |
| 20×20 | 0 | 10 | 0 |
| 30×20 | 0 | 10 | 0 |
| 50×50 | 0 | 0 | 10 |

![Solver-Status](../../figures/jssp_core/benchmark/cp_sat_status.png)

| Solver | Makespan (Mittel) | Laufzeit (ms) | Mittlerer LB-Gap (%) |
|---|---:|---:|---:|
| CP-SAT 5 s | 1696,6 | 4370,219 | 29,260 |
| CP-SAT 1 s | 1763,0 | 1034,588 | 34,371 |
| ND-MWR | 1889,2 | 9,350 | 44,089 |
| ND-FDD/MWR | 1930,2 | 9,636 | 47,256 |
| FDD/MWR | 2146,4 | 16,602 | 63,667 |

Bei 20×20 verbessert CP-SAT mit 5-s-Budget den mittleren Makespan gegenüber ND-MWR um 10,19 %, bei etwa 467-facher gemessener Laufzeit. Dies ist eine deskriptive Gegenüberstellung von Mittelwerten, kein Nachweis einer allgemeinen Überlegenheit.

![Qualität und Laufzeit](../../figures/jssp_core/benchmark/quality_vs_runtime.png)

![Abstand zur Untergrenze](../../figures/jssp_core/benchmark/lower_bound_gap.png)

![NonDelay-Vergleich](../../figures/jssp_core/benchmark/nondelay_improvement.png)

![Verteilung der Lösungsqualität](../../figures/jssp_core/benchmark/performance_boxplots.png)

## 10. Zusatzexperiment 05b – CP-SAT-Diagnostik bei 50×50

Datei: `experiments/jssp_core/05b_cp_sat_diagnostics.py`

### 10.1 Ausgangsproblem und reproduzierte Instanz

Im ursprünglichen Benchmark lieferten alle zehn CP-SAT-Versuche für 50×50 den Status UNKNOWN, während die Heuristiken vollständige gültige Schedules erzeugten. UNKNOWN ist daher kein Hinweis darauf, dass die Instanzen unlösbar sind.

Für die zusätzliche Untersuchung wird Seed 42 verwendet. Der Hash `0da24a55e906e40059885d5d4ddba416` stimmt mit der Original-CSV überein. Untergrenze: 3054; Horizont: 126601; 2500 Operationen.

Der erste detaillierte Diagnoselauf mit 5-s-Budget meldete `Stopped after presolve`, 0 Branches, 0 Conflicts und 15,035 s Solver-Walltime. Dieser konkrete Lauf erreichte die reguläre Suche nicht. Daraus kann jedoch nicht abgeleitet werden, dass alle vorherigen UNKNOWN-Läufe dieselbe Ursache hatten.

### 10.2 Modellgröße und Presolve

| Modellbestandteil | Ursprünglich | Mit Presolve | Ohne Presolve (nach interner Aufbereitung) |
|---|---:|---:|---:|
| Variablen | 5001 | 2501 | 5001 |
| Intervalle | 2500 | 2500 | 2500 |
| Lineare Zweivariablenbedingungen | 4950 | 4950 | 7450 |
| NoOverlap | 50 | 50 | 50 |

Die affine Relation $E=S+p$ erlaubt die Eliminierung von 2500 Variablen. Der reduzierte Suchraum kann die spätere Suche begünstigen. Vollständiges Abschalten der Vorverarbeitung ist daher nicht automatisch eine Verbesserung.

### 10.3 Diagnostik-Konfiguration

```python
solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 5
solver.parameters.num_search_workers = 16
solver.parameters.random_seed = 42
solver.parameters.log_search_progress = True
solver.parameters.cp_model_presolve = True
solver.parameters.max_presolve_iterations = 1
```

Für jede Konfiguration wird ein neues Modell über `_build_model()` erstellt. Die private Methode `_extract_solution()` überführt erfolgreiche Lösungen in den Original-Schedule. Die Verwendung privater Methoden dient hier der Untersuchung; sie ist versionsabhängig.

### 10.4 Beobachtete Ergebnisse der vier Konfigurationen

| Konfiguration | Budget (s) | Gemessene Laufzeit (s) | Makespan | Branches | Status |
|---|---:|---:|---:|---:|---|
| Default | 5 | 5,368 | 4675 | 2305 | FEASIBLE |
| Limited Presolve | 5 | 5,355 | 4675 | 1152 | FEASIBLE |
| No Presolve | 5 | 4,114 | — | 869 | UNKNOWN |
| Longer Budget | 30 | 5,529 | 4654 | 1497 | FEASIBLE |

Alle drei zurückgegebenen Schedules wurden laut Protokoll vollständig und gültig bewertet. Der Originalbenchmark wird dadurch nicht überschrieben. Das Zusatzexperiment enthält lediglich eine Instanz und einen Lauf je Konfiguration.

### 10.5 Vergleich mit der klassischen Referenz

Auf derselben Instanz erzielte ND-FDD/MWR einen Makespan von 4705 in 225,046 ms, ND-MWR 4728 in 221,501 ms. Die beste zusätzliche CP-SAT-Lösung erreicht 4654, also 1,08 % Verbesserung gegenüber 4705. Aufgrund der beobachteten Zeitinkonsistenzen wird das rechnerische Laufzeitverhältnis nicht als belastbarer Geschwindigkeitsnachweis verwendet.

Für Limited Presolve sind folgende Suchereignisse protokolliert:

| Interne Log-Zeit | Ereignis | Wert |
|---|---|---:|
| 0,20 s | Initiale Untergrenze | 3343 |
| 0,31 s | Verbesserte Untergrenze | 3349 |
| 3,37 s | Erste zulässige Lösung (`fs_random_no_lp`) | 4954 |
| 3,47 s | Verbesserte Lösung (`no_lp`) | 4676 |
| 3,57 s | Verbesserte Lösung (`graph_arc_lns`) | 4675 |
| 18,97 s | Verbesserte Untergrenze (`probing`) | 3458 |

Die beteiligten Subsolver verdeutlichen das Portfolio-Prinzip: unterschiedliche Suchverfahren, LP-basierte Ansätze und Large Neighborhood Search (LNS) kooperieren. LNS kann Teile eines bestehenden Schedules freigeben und erneut optimieren. Dies ist ein Ansatz für zukünftige lokale Neuplanung, kein bereits getesteter eigener Algorithmus.

Die beste berichtete Untergrenze ist 3458. Für dieselbe Instanz ergibt sich zusammen mit dem besten gültigen Makespan:

$$3458\le C^*_{\max}\le4654.$$

Der relative Abstand mit dem zulässigen Zielwert als Nenner beträgt $(4654-3458)/4654=25,70\,\%$. Er unterscheidet sich vom zuvor verwendeten Gap mit der Untergrenze im Nenner. Ein Optimalitätsnachweis liegt für diese Lösung nicht vor.

### 10.6 Offene Frage: inkonsistente Zeitmessungen

Das Protokoll enthält interne Zeitstempel bis 18,97 bzw. 19,00 s, obwohl die abschließenden Solver-Walltimes nur 4,833 bzw. 3,603 s betragen. Der 30-s-Lauf beendet sich mit FEASIBLE bereits nach gemessenen 5,529 s. Der zuerst beobachtete 15-s-Presolve wiederholt sich in den späteren Versuchen nicht in gleicher Form. Die Ursache ist unbekannt. Die Zeitwerte werden unverändert als Beobachtungen dokumentiert und nicht als konsistente Konvergenzkurve interpretiert.

Für eine spätere kontrollierte Untersuchung:

```bash
cd ~/projects/industrial-ai-scheduling/external/unified-graph-rl-jssp
/usr/bin/time -v .venv/bin/python ../../experiments/jssp_core/05b_cp_sat_diagnostics.py
```

Ein zusätzlicher Vergleich mit einem Worker, ohne Debugger, mit dokumentierter Systemlast und mehreren Wiederholungen ist sinnvoll. Ein unabhängiges Prozesszeitlimit wäre erforderlich, wenn eine harte externe Deadline garantiert werden muss. Diese Untersuchungen wurden noch nicht durchgeführt.

**Schlussfolgerung:** Die erste Diagnose zeigt einen Presolve-Abbruch; spätere Läufe zeigen dagegen, dass die konkrete 50×50-Instanz mit CP-SAT lösbar ist. Eine generelle Skalierungsgrenze von CP-SAT oder ein Vorteil einer noch nicht getesteten KI-Policy ist dadurch nicht nachgewiesen.

## 11. Reproduzierbarkeit und Ergebnisartefakte

```text
industrial-ai-scheduling/
├── docs/modules/
│   └── Module_04_JSSP_Core_and_Classical_Optimization_DE.md
├── experiments/jssp_core/
│   ├── 01_inspect_instance.py
│   ├── 02_inspect_schedule.py
│   ├── 03_run_heuristics.py
│   ├── 04_run_cp_sat.py
│   ├── 05_benchmark_solvers.py
│   ├── 05b_cp_sat_diagnostics.py
│   └── 06_analyze_results.py
├── results/jssp_core/
│   ├── scalability_benchmark.csv
│   ├── benchmark_summary.csv
│   └── solver_status_summary.csv
└── figures/jssp_core/
    ├── static/
    ├── animations/
    └── benchmark/
        ├── makespan_comparison.png
        ├── runtime_scalability.png
        ├── lower_bound_gap.png
        ├── cp_sat_status.png
        ├── quality_vs_runtime.png
        ├── nondelay_improvement.png
        └── performance_boxplots.png
```

Optionale Inspektion des internen Suchverlaufs: `04b_inspect_cp_sat.py`, sofern lokal angelegt. Der Verzeichnisbaum beschreibt die vorgesehene Projektstruktur; er ist keine erneute Inventur des lokalen Repositorys.

### 11.1 Ausführung der Experimente

```bash
cd ~/projects/industrial-ai-scheduling/external/unified-graph-rl-jssp
uv run --no-sync python ../../experiments/jssp_core/01_inspect_instance.py
uv run --no-sync python ../../experiments/jssp_core/02_inspect_schedule.py
uv run --no-sync python ../../experiments/jssp_core/03_run_heuristics.py
uv run --no-sync python ../../experiments/jssp_core/04_run_cp_sat.py
# Regenerate only when the original benchmark has been backed up.
uv run --no-sync python ../../experiments/jssp_core/05_benchmark_solvers.py
uv run --no-sync python ../../experiments/jssp_core/05b_cp_sat_diagnostics.py
uv run --no-sync python ../../experiments/jssp_core/06_analyze_results.py
```

Die erneute Auswertung benötigt keine erneute Solver-Ausführung. Bei Bedarf sind Pandas und Matplotlib in der projektspezifischen Umgebung zu installieren und deren tatsächliche Versionen zu dokumentieren. Eine vollständige Sicherung der generierten Instanzdaten zusätzlich zu Seeds und Hashes ist für zukünftige Experimente empfehlenswert.

### 11.2 Git-Workflow

```bash
cd ~/projects/industrial-ai-scheduling
git status --short
git add docs/modules/Module_04_JSSP_Core_and_Classical_Optimization_DE.md
git add experiments/jssp_core/
git add results/jssp_core/scalability_benchmark.csv
git add results/jssp_core/benchmark_summary.csv
git add results/jssp_core/solver_status_summary.csv
git add figures/jssp_core/
git diff --cached --stat
git diff --cached --check
git status --short
git commit -m "feat: add classical JSSP solvers and scalability benchmark"
git push origin main
```

Vor dem Commit sind Dateigrößen, gegebenenfalls ignorierte Dateien, lokale Pfade und Inhalte zu prüfen. Die externen Repositorys, virtuellen Umgebungen und private Debugger-Ausgaben werden nicht in das öffentliche Projekt übernommen. Die Versionsdokumentation wird bei Bedarf separat aktualisiert. Der tatsächliche Commit und Push erfolgen lokal; sie werden in diesem Dokument nicht als bereits ausgeführt behauptet.

## 12. Grenzen der aktuellen Evaluation

- Nur fünf Zufallsinstanzen pro Problemklasse, keine statistisch belastbare repräsentative Stichprobe.
- Ein Lauf pro Solver-Konfiguration; keine wiederholten stabilisierten Laufzeitmessungen.
- Unterschiedliche Parallelisierung und keine einheitliche harte Rechenzeitgrenze.
- CP-SAT-Zeitinkonsistenzen noch nicht geklärt.
- Keine systematische Optimierung der CP-SAT-Konfiguration für alle Instanzen.
- Statische deterministische Instanzen; keine Maschinenstörungen, Ankunftsprozesse oder zufälligen Ausführungsdauern.
- Keine GNN-Ergebnisse in diesem Modul; keine Aussage über die Überlegenheit einer gelernten Strategie.

## 13. Abschluss und Übergang zu Module 05

| Aufgabe | Stand |
|---|---|
| Umgebung und Debugging | Lokal erfolgreich |
| Datenmodell und Zustandsübergänge | Lokal untersucht |
| Neun klassische Heuristiken | Lokal validiert |
| CP-SAT und FT06 | Optimalwert erreicht; Statusausschnitt unvollständig |
| 330 Benchmark-Läufe | Abgeschlossen |
| Statistische Auswertung | Mit bereitgestellter CSV ausgeführt |
| CP-SAT-Diagnostik | Zusatzexperiment abgeschlossen; Zeitursache offen |
| Dokumentation | Vorliegend |
| Git-Integration | Lokal noch zu bestätigen |

Im nächsten Modul wird die originale GNN-Architektur einschließlich Graphrepräsentation, Actor/Critic, Aktionsmaskierung und Checkpoint-Loading untersucht. Danach wird die vortrainierte Policy auf identischen JSSP-Instanzen evaluiert. Als starke klassische Vergleichsverfahren dienen insbesondere ND-MWR, ND-FDD/MWR sowie CP-SAT mit explizit dokumentierter Konfiguration und Rechenzeit. Lösungsqualität, Gültigkeit und Laufzeit müssen gemeinsam bewertet werden.

## 14. Quellen und Referenzen

- Originalrepository: https://github.com/proto-lab-ro/unified-graph-rl-jssp — bereitgestellter Quellcode, insbesondere `instances/jssp.py`, `schedule/jssp.py`, `solver/heuristics.py`, `solver/optimal.py`, `environments/jssp.py` und `vizualisation.py`.
- Google OR-Tools: https://developers.google.com/optimization/cp/cp_solver
- Experimentelle Primärdaten: `results/jssp_core/scalability_benchmark.csv`, lokale FT06-Ausführungsprotokolle sowie die separaten CP-SAT-Diagnoseprotokolle vom 04.12.2026.
- Analyse: `experiments/jssp_core/06_analyze_results.py` und die daraus erzeugten Statistiktabellen und Diagramme.
