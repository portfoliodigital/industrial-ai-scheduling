# Module 03 – Produktionssimulation mit JobShopLab

## Industrial AI Scheduling

**Themenbereich:** Diskrete Ereignissimulation, Steuerungsschnittstellen und experimentelle Evaluation

## 1. Zielsetzung

Ziel dieses Moduls ist die praktische Untersuchung des JobShopLab-Frameworks anhand einer vollständigen, reproduzierbaren Produktionssimulation. Aufbauend auf den Modulen 01 und 02 werden eigene Experimentprogramme außerhalb der externen Forschungssoftware entwickelt.

Die Schwerpunkte sind:

- Einrichtung und Prüfung der projektspezifischen Python-Umgebung
- Analyse der Konfiguration und der Gymnasium-Schnittstelle
- Untersuchung von Produktionszuständen und Zustandsübergängen
- Implementierung einer einfachen Referenzstrategie
- Erfassung und Visualisierung experimenteller Daten
- Vorbereitung weiterführender Vergleiche mit klassischen und KI-basierten Scheduling-Verfahren

## 2. Externe Forschungssoftware

JobShopLab wird als eigenständiges Repository unter `external/jobshoplab/` verwaltet. Die eigenen Experimente werden unter `experiments/jobshoplab/` abgelegt.

Repository: https://github.com/proto-lab-ro/jobshoplab

Dokumentation: https://proto-lab-ro.github.io/jobshoplab/

### 2.1 Abhängigkeiten und virtuelle Umgebung

```bash
cd ~/projects/industrial-ai-scheduling/external/jobshoplab
uv sync --locked --python 3.12.16 --extra dev
uv run --locked --extra dev python -c "import jobshoplab; print(jobshoplab.__file__)"
```

| Komponente | Konfiguration |
|---|---|
| Python | 3.12.16 |
| Paketmanager | uv 0.13.12 |
| Virtuelle Umgebung | external/jobshoplab/.venv |
| Abhängigkeiten | pyproject.toml und uv.lock |
| Schnittstelle | Gymnasium |
| Datenanalyse | Pandas, Matplotlib |

Die Installation der Abhängigkeiten und die Ausführung eigener Experimente wurden erfolgreich durchgeführt. Eine GPU ist für die hier untersuchte Simulation nicht erforderlich.

### 2.2 Versionsnachweis

```bash
cd ~/projects/industrial-ai-scheduling
git -C external/jobshoplab rev-parse HEAD
git -C external/jobshoplab status --short
git -C external/unified-graph-rl-jssp rev-parse HEAD
```

Die Commit-Hashes sind zusammen mit `docs/architecture/External_Repository_Versions.md` zu pflegen. Die tatsächlichen Hashes werden hier nicht durch angenommene Werte ersetzt.

## 3. Entwicklungs- und Debugging-Konfiguration

### 3.1 Python-Interpreter

In Visual Studio Code wird über `Python: Select Interpreter` der Interpreter `external/jobshoplab/.venv/bin/python` ausgewählt. Der separat installierte Basisinterpreter enthält nicht notwendigerweise die benötigten Bibliotheken.

### 3.2 Arbeitsverzeichnis

Das Arbeitsverzeichnis bestimmt die Auflösung relativer Datenpfade. JobShopLab verwendet unter anderem den relativen Pfad `data/jssp_instances/spec_files/ft06`.

```bash
cd ~/projects/industrial-ai-scheduling/external/jobshoplab
pwd
ls -l data/jssp_instances/spec_files/ft06
uv run --locked --extra dev python ../../experiments/jobshoplab/01_initialize_env.py
```

Die Existenz der Instanzdatei wurde lokal überprüft. Die eigene Python-Datei muss sich nicht im externen Repository befinden.

### 3.3 VS-Code-Startkonfiguration

Datei: `.vscode/launch.json` im Projektstammverzeichnis.

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "JobShopLab: Run Current File",
            "type": "debugpy",
            "request": "launch",
            "program": "${file}",
            "python": "${workspaceFolder}/external/jobshoplab/.venv/bin/python",
            "cwd": "${workspaceFolder}/external/jobshoplab",
            "console": "integratedTerminal",
            "justMyCode": false
        }
    ]
}
```

| Tastenkombination | Funktion |
|---|---|
| F5 | Debugging starten / fortsetzen |
| Ctrl + F5 | Ohne Debugging starten |
| F9 | Haltepunkt setzen |
| F10 | Step Over |
| F11 | Step Into |
| Shift + F11 | Step Out |

Die Ausführung über die Startkonfiguration wurde eingerichtet. Die gewöhnliche Schaltfläche zum Ausführen einer Python-Datei verwendet diese Konfiguration nicht zwingend.

### 3.4 Automatische Pfadauflösung

Im Experiment 05 wurde zusätzlich eine vom Startverzeichnis unabhängige Pfadauflösung erfolgreich eingesetzt:

```python
import os
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
jobshoplab_root = project_root / "external" / "jobshoplab"
os.chdir(jobshoplab_root)
```

`__file__` bezeichnet die Skriptdatei, `Path.cwd()` das aktuelle Arbeitsverzeichnis. `os.chdir()` verändert das Arbeitsverzeichnis des laufenden Prozesses. Eigene Ergebnisdateien werden daher über `project_root` adressiert.

## 4. Grundbegriffe der Produktionsablaufplanung

| Begriff | Bedeutung |
|---|---|
| Job | Fertigungsauftrag bzw. zusammenhängende Fertigungsaufgabe |
| Operation | Einzelner Arbeitsgang eines Jobs |
| Machine | Ressource zur Bearbeitung einer Operation |
| Component | Allgemeine funktionale Komponente des Produktionssystems |
| Transition | Zustandsübergang einer Komponente |
| Makespan | Zeitpunkt der Fertigstellung des letzten Jobs bei Startzeit null |
| Dispatching Rule | Prioritätsregel zur Auswahl einer bearbeitbaren Operation |

Beim klassischen Job Shop Scheduling Problem (JSSP) besitzt jeder Job eine vorgegebene Reihenfolge von Operationen. Eine Maschine kann jeweils höchstens eine Operation gleichzeitig bearbeiten.

Die untersuchte Instanz `ft06` besitzt sechs Jobs mit jeweils sechs Operationen auf sechs Maschinen, insgesamt also 36 Operationen. Der bekannte optimale Makespan der klassischen Instanz beträgt 55 Zeiteinheiten.

## 5. Initialisierung der Simulationsumgebung

Datei: `experiments/jobshoplab/01_initialize_env.py`.

```python
from jobshoplab import JobShopLabEnv, load_config

config = load_config("getting_started_config")
env = JobShopLabEnv(config=config, seed=42)
try:
    print("Config type:", type(config))
    print("Config title:", config.title)
    print("Action space:", env.action_space)
    print("Observation space:", env.observation_space)
finally:
    env.close()
```

Dieser kompakte Referenzcode fasst die bereits erfolgreich verwendeten Schnittstellen zusammen.

### 5.1 Konfigurationsobjekte

Die Konfiguration wird aus `data/config/getting_started_config.yaml` geladen. Die lokale Ausgabe bestätigte den Typ `jobshoplab.types.config_types.Config` und den Titel `Dev Environment`.

Zur Untersuchung verschachtelter Objekte stehen folgende Python-Funktionen zur Verfügung:

```python
from pprint import pprint
import inspect

print(type(config))
pprint(vars(config))
print(inspect.getsource(type(config)))
```

Die Attribute eines YAML-Dokuments dürfen nicht ohne Prüfung als gleichnamige Attribute des geladenen Python-Objekts vorausgesetzt werden. Der ursprüngliche Zugriff `config.spec_repository.dir` führte zu einem `AttributeError`.

### 5.2 Reproduzierbarkeit

Bei der verwendeten Folge aus Konstruktor mit `seed=42` und anschließendem `reset(seed=42)` lieferte `info` tatsächlich folgende Werte:

```text
env_seed: 43
random_first_state: 2147483648
torch_rng_state: 43
torch_seed: 43
```

Für spätere Vergleiche sind daher sowohl die angeforderten als auch die tatsächlich gemeldeten Seeds und die Reihenfolge der Initialisierung zu dokumentieren. Die genaue interne Seed-Logik ist anhand der verwendeten Repository-Version zu prüfen.

## 6. Aktions- und Beobachtungsschnittstelle

### 6.1 Action Space

Die lokale Initialisierung ergab `Discrete(2)`.

| Aktion | Beobachtete Bedeutung |
|---|---|
| 0 | Aktuellen Kandidaten in der untersuchten Situation überspringen |
| 1 | Aktuellen Kandidaten akzeptieren |

Das Verhalten wurde mit Einzelschrittexperimenten überprüft. Die Aktion ist kein direkter Job-Index.

### 6.2 Observation Space

| Feld | Dimension | Interpretation |
|---|---|---|
| job_running | 6 | Aktive Jobs |
| job_executed_on_machine | 6 × 6 | Job-Maschinen-Statusmatrix |
| job_progression | 6 | Bearbeitungsfortschritt der Jobs |
| machine_running | 6 | Aktive Maschinen |
| machine_progression | 6 | Bearbeitungsfortschritt der Maschinen |
| available_jobs | 6 | Verfügbarkeitsindikatoren der Jobs |
| current_time | 1 | Normalisierte Simulationszeit |
| current_transition | 3 | Kodierung des aktuellen Übergangs |

Die Beobachtung wird als Dictionary zurückgegeben und enthält insgesamt 70 skalare Einträge. Dies ist keine Aussage über die Eingabedimension eines anderen GNN-Modells.

`available_jobs` allein reicht nicht aus, um alle Ressourcenkonflikte zu bestimmen. Hierfür werden zusätzlich die tatsächlich angebotenen Übergänge betrachtet.

### 6.3 Kodierung des aktuellen Übergangs

Die initiale Beobachtung enthielt `[0.16666667, 0.0, 0.0]`. Der tatsächlich angebotene Übergang lautete:

```text
ComponentTransition(component_id='m-2',
                    new_state=<MachineStateState.SETUP: 'Setup'>,
                    job_id='j-0')
```

Nach dem Überspringen dieses Kandidaten lautete die Kodierung `[0.08333334, 0.16666667, 0.0]`; der nächste Kandidat betraf `m-1` und `j-1`.

Die Komponenten-ID darf somit nicht einfach durch Multiplikation der normalisierten Komponente mit der Maschinenanzahl rekonstruiert werden. Für die eigenen Controller werden die tatsächlichen IDs der Übergangsobjekte verwendet. Die genaue Normalisierungsformel bleibt Gegenstand der Quellcodeanalyse.

## 7. Diskrete Ereignissimulation und Steuerung

### 7.1 Steuerungsschleife

```text
Observation
    |
    v
Scheduling Policy
    |
    v
Action (0 or 1)
    |
    v
JobShopLab Environment / Middleware / State Machine
    |
    v
Updated Observation, Reward, Termination, Information
```

Die Schnittstelle folgt dem Gymnasium-Muster:

```python
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(action)
```

Ein Entscheidungsschritt entspricht nicht zwingend einem festen physikalischen Zeitintervall. Mehrere Aktionen können zum selben Simulationszeitpunkt ausgeführt werden. Ein Aufruf von `step()` kann zudem mehrere Fertigstellungsereignisse verarbeiten.

### 7.2 Einzelschrittexperiment

Bei der ersten akzeptierten Aktion wurde beobachtet:

| Messgröße | Vor der Aktion | Nach der Aktion |
|---|---|---|
| Simulationszeit | 0 | 0 |
| job_running[0] | False | True |
| machine_running[2] | False | True |
| job_progression[0] | 0 | 0 |
| no_op | – | False |
| makespan | – | None |

Der Start einer Operation ist nicht mit ihrer Fertigstellung gleichzusetzen. Die Fortschrittswerte erhöhten sich erst in nachfolgenden Schritten.

## 8. Referenzcontroller: Always Accept

Datei: `experiments/jobshoplab/02_run_simulation.py`.

Die Referenzstrategie akzeptiert jeden angebotenen Übergang, ohne eine Prioritätsbewertung durchzuführen. Sie dient als einfacher Funktionstest und Vergleichspunkt, nicht als optimierter Scheduling-Algorithmus.

```python
from jobshoplab import JobShopLabEnv, load_config

config = load_config("getting_started_config")
env = JobShopLabEnv(config=config, seed=42)
try:
    observation, info = env.reset(seed=42)
    total_reward = 0.0
    for step in range(10000):
        observation, reward, terminated, truncated, info = env.step(1)
        total_reward += reward
        if terminated or truncated:
            break
    print("Total steps:", step + 1)
    print("Total reward:", total_reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)
    print("Makespan:", info.get("makespan"))
    print("Final job progression:", observation["job_progression"])
finally:
    env.close()
```

### 8.1 Verifiziertes Experimentergebnis

| Kennzahl | Messwert |
|---|---:|
| Instanz | ft06 |
| Entscheidungsschritte | 36 |
| Fertiggestellte Operationen | 36/36 |
| Makespan | 68 |
| Kumulierte Belohnung | 0.8896551724137931 |
| terminated | True |
| truncated | False |
| Job-Fortschritt am Ende | (6, 6, 6, 6, 6, 6) |

```text
=== Simulation Results ===
Total steps: 36
Total reward: 0.8896551724137931
Terminated: True
Truncated: False
Makespan: 68
Final job progression: (6, 6, 6, 6, 6, 6)
```

### 8.2 Bewertung gegenüber dem bekannten Optimum

Unter der Voraussetzung vergleichbarer klassischer JSSP-Bedingungen ergibt sich:

$$
\mathrm{Gap}=\frac{68-55}{55}\cdot 100\%=23.64\%.
$$

Eine Reduktion von 68 auf 55 entspräche einer relativen Verbesserung von 19.12 % gegenüber der Referenzstrategie. Das Optimum wurde in diesem Modul nicht erneut mit einem exakten Solver berechnet.

### 8.3 Belohnung und Zeitnormalisierung

In diesem Lauf waren die Belohnungen der ersten 35 Schritte null; im letzten Schritt betrug die Belohnung etwa 0.8897. Dies ist ein beobachtetes Beispiel für eine terminale bzw. sparse Belohnung. Die vollständige Reward-Formel wurde nicht verifiziert.

Der letzte normalisierte Zeitwert betrug 0.3452 bei einer tatsächlichen Simulationszeit von 68. Daraus lässt sich ein Skalierungsfaktor von ungefähr 197 ableiten. Die genaue Definition dieses Faktors ist separat im Quellcode zu prüfen.

## 9. Erfassung experimenteller Daten

Datei: `experiments/jobshoplab/03_trace_simulation.py`.

Die eigene Experimentimplementierung erfasst nach jedem Entscheidungsschritt einen Datensatz. Die Daten werden als CSV-Datei gespeichert:

`results/jobshoplab/ft06_always_accept_trace.csv`

### 9.1 Datenstruktur

| Spalte | Beschreibung |
|---|---|
| step | Entscheidungsschritt |
| action | Steuerungsaktion |
| simulation_time | Tatsächliche Simulationszeit |
| normalized_time | Normalisierte Zeit |
| completed_operations | Summe der Job-Fortschritte |
| running_jobs | Anzahl aktiver Jobs |
| running_machines | Anzahl aktiver Maschinen |
| reward | Belohnung des Schritts |
| terminated, truncated | Abbruch- und Endindikatoren |
| job_0_progress bis job_5_progress | Individuelle Job-Fortschritte |

Beispiel für die Datenerfassung und den Export:

```python
import csv
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
output_dir = project_root / "results" / "jobshoplab"
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "ft06_always_accept_trace.csv"

# Extract a record after an environment step
progress = observation["job_progression"]
record = {
    "step": step + 1,
    "action": action,
    "simulation_time": env.state.state.time.time,
    "normalized_time": float(observation["current_time"][0]),
    "completed_operations": sum(progress),
    "running_jobs": sum(observation["job_running"]),
    "running_machines": sum(observation["machine_running"]),
    "reward": float(reward),
    "terminated": terminated,
    "truncated": truncated,
}
for job_id, value in enumerate(progress):
    record[f"job_{job_id}_progress"] = value
records.append(record)

# Export all collected records after the simulation
with output_file.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
```

Der Ausschnitt setzt die im Experiment initialisierten Variablen und die Simulationsschleife voraus.

### 9.2 Verifizierte Ausgabe

```text
Step:  32 | Time: 60 | Completed: 31/36
Step:  33 | Time: 60 | Completed: 31/36
Step:  34 | Time: 64 | Completed: 34/36
Step:  35 | Time: 67 | Completed: 35/36
Step:  36 | Time: 68 | Completed: 36/36
```

Die CSV-Datei wurde erfolgreich erzeugt. Die erneute Simulation ergab dieselben Kennzahlen wie der ursprüngliche Referenzlauf. Dies bestätigt die Wiederholung dieses konkreten Experiments, nicht die allgemeine statistische Robustheit der Strategie.

## 10. Visualisierung der Versuchsergebnisse

Datei: `experiments/jobshoplab/04_visualize_results.py`.

Pandas liest die experimentellen Daten ein; Matplotlib erstellt die wissenschaftlichen Abbildungen. Die Visualisierung ist von der Simulation getrennt und benötigt keine erneute Initialisierung von JobShopLab.

```python
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[2]
input_file = project_root / "results/jobshoplab/ft06_always_accept_trace.csv"
output_dir = project_root / "figures/jobshoplab"
output_dir.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(input_file)

fig, ax = plt.subplots(figsize=(10, 5))
ax.step(df["simulation_time"], df["completed_operations"], where="post")
ax.set_xlabel("Simulation Time")
ax.set_ylabel("Completed Operations")
ax.set_title("FT06 - Overall Production Progress")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(output_dir / "production_progress.png", dpi=300)
plt.close(fig)
```

### 10.1 Ergebnisartefakte

| Datei unter figures/jobshoplab/ | Inhalt |
|---|---|
| production_progress.png | Kumulierte Fertigstellung der Operationen |
| job_progression.png | Individueller Fortschritt der sechs Jobs |
| machine_activity.png | Anzahl aktiver Maschinen je Entscheidungsschritt |
| time_progression.png | Entwicklung der tatsächlichen Simulationszeit |

Die erfolgreiche Ausführung des Visualisierungsprogramms wurde gemeldet; die einzelnen Bilddateien wurden hier nicht unabhängig inspiziert.

### 10.2 Grenzen der Datenerfassung

Die Maschinenaktivität an Entscheidungspunkten ist keine zeitgewichtete Maschinenauslastung. Für eine exakte Auslastung und ein vollständiges Gantt-Diagramm müssen die Start- und Endzeiten jeder Operation sowie ihre Maschinenzuordnung erfasst werden. Die vorhandenen CSV-Daten allein reichen hierfür nicht aus.

## 11. Untersuchung der Kandidatenauswahl

Datei: `experiments/jobshoplab/05_heuristic_controller.py`.

Der verifizierte Entwicklungsstand dieses Experiments untersucht die Kandidatenliste und die Wirkung einer ablehnenden Aktion. Eine vollständige SPT- oder MWR-Implementierung ist nicht als validiertes Ergebnis dieses Moduls anzusehen.

```python
transitions = env.state.possible_transitions
for index, transition in enumerate(transitions):
    print(index, transition)

observation, reward, terminated, truncated, info = env.step(0)
print(info)
for index, transition in enumerate(env.state.possible_transitions):
    print(index, transition)
```

### 11.1 Initiale Ressourcenkonflikte

| Kandidat | Job-ID | Komponenten-ID | Neuer Zustand |
|---:|---|---|---|
| 0 | j-0 | m-2 | SETUP |
| 1 | j-1 | m-1 | SETUP |
| 2 | j-2 | m-2 | SETUP |
| 3 | j-3 | m-1 | SETUP |
| 4 | j-4 | m-2 | SETUP |
| 5 | j-5 | m-1 | SETUP |

Zu Beginn konkurrieren die Jobs 0, 2 und 4 um Maschine 2; die Jobs 1, 3 und 5 konkurrieren um Maschine 1.

### 11.2 Wirkung von Action 0

| Kennzahl | Vorher | Nachher |
|---|---|---|
| Kandidatenanzahl | 6 | 5 |
| Erster Kandidat | j-0 / m-2 | j-1 / m-1 |
| Simulationszeit | 0 | 0 |
| Aktive Jobs | 0 | 0 |
| Aktive Maschinen | 0 | 0 |
| no_op | – | True |
| no_op_count | – | 1 |

Damit ist das Überspringen des ersten Kandidaten für diesen Zustand empirisch bestätigt. Das Verhalten bei wiederholter Ablehnung sämtlicher Kandidaten ist noch nicht validiert.

## 12. Übergang zu klassischen und graphbasierten Scheduling-Verfahren

| Verfahren | Entscheidungsprinzip |
|---|---|
| Always Accept | Ersten angebotenen Übergang akzeptieren |
| SPT | Kürzeste Bearbeitungszeit der nächsten Operation |
| MWR / MWKR | Größte verbleibende Bearbeitungszeit eines Jobs |
| GNN + PPO | Durch Training erlernte graphbasierte Entscheidungsstrategie |
| CP-SAT | Mathematische Optimierung unter Nebenbedingungen |

Klassische Prioritätsregeln dienen als Vergleichsverfahren. Ihre erneute Implementierung stellt für sich genommen keinen neuen Forschungsbeitrag dar.

Das separate Repository `unified-graph-rl-jssp` soll im nächsten Modul auf vorhandene Solver, Benchmark-Skripte und Modellinferenz untersucht werden. Die direkte Übertragbarkeit seiner Solver auf die binäre JobShopLab-Schnittstelle darf nicht vorausgesetzt werden.

```bash
cd ~/projects/industrial-ai-scheduling/external/jobshoplab
git grep -inE 'shortest processing|most work remaining|mwkr|spt|dispatching'

cd ../unified-graph-rl-jssp
ls src/jssp_core/solver/
git grep -n 'job_heuristic_factory'
```

Die Wiederverwendung vorhandener Implementierungen hat Vorrang. Eigene Entwicklungsarbeit konzentriert sich anschließend auf Experimentautomatisierung, Verteilungsänderungen, strukturelle Generalisierung und Robustheitsbewertung.

## 13. Fehleranalyse und technische Erkenntnisse

| Fehlerbild | Ursache / Befund | Maßnahme |
|---|---|---|
| ModuleNotFoundError: jobshoplab | Basisinterpreter statt Projektumgebung | Projektinterpreter oder uv run verwenden |
| AttributeError: Config has no attribute spec_repository | Unzutreffender Attributpfad | Tatsächliche Objektstruktur untersuchen |
| FileNotFound: ft06 | Relativer Datenpfad bei falschem Arbeitsverzeichnis | cwd bzw. os.chdir korrekt setzen |
| uv: --locked / --extra has no effect | uv außerhalb des vorgesehenen Python-Projekts gestartet | Im externen Repository starten |
| Python: can't open file | Skriptpfad relativ zum falschen Startverzeichnis | Startverzeichnis und Skriptpfad prüfen |

Hilfreiche Diagnosebefehle:

```python
import sys
from pathlib import Path

print("Interpreter:", sys.executable)
print("Working directory:", Path.cwd())
print("Instance exists:", Path("data/jssp_instances/spec_files/ft06").exists())
```

## 14. Projektstruktur und Versionsverwaltung

```text
industrial-ai-scheduling/
├── .vscode/launch.json
├── docs/modules/
│   ├── Module_01_Development_Environment_DE.md
│   ├── Module_02_Git_and_GitHub_DE.md
│   └── Module_03_JobShopLab_Simulation_Framework_DE.md
├── external/
│   ├── jobshoplab/
│   └── unified-graph-rl-jssp/
├── experiments/jobshoplab/
│   ├── 01_initialize_env.py
│   ├── 02_run_simulation.py
│   ├── 03_trace_simulation.py
│   ├── 04_visualize_results.py
│   └── 05_heuristic_controller.py
├── results/jobshoplab/ft06_always_accept_trace.csv
└── figures/jobshoplab/
```

Weitere reservierte Experimente (`06_compare_policies.py`, `07_parameter_study.py`, `08_robustness_study.py`) sind keine abgeschlossenen Ergebnisse. Ihre Umsetzung wird nach Prüfung der vorhandenen Solver priorisiert.

### 14.1 Abschluss des Entwicklungsstands

```bash
cd ~/projects/industrial-ai-scheduling
git status --short
git diff
git add docs/modules/Module_03_JobShopLab_Simulation_Framework_DE.md
git add experiments/jobshoplab/0[1-5]_*.py
git add results/jobshoplab/ft06_always_accept_trace.csv
git add figures/jobshoplab/*.png
git diff --cached --stat
git diff --cached --check
git commit -m "feat: add JobShopLab simulation baseline and experiment analysis"
git push
```

Vor dem Commit sind die tatsächlich vorhandenen Dateien, Ausschlussregeln und Inhalte zu prüfen. Leere Platzhalter, externe Repositories und virtuelle Umgebungen sollen nicht versehentlich veröffentlicht werden. Die portable VS-Code-Konfiguration kann bei Bedarf separat aufgenommen werden.

## 15. Modulstatus und nächste Schritte

| Aufgabe | Status |
|---|---|
| Python-Umgebung und VS Code | Abgeschlossen |
| Initialisierung und Beobachtungsanalyse | Abgeschlossen |
| Einzelschritt mit Action 1 | Verifiziert |
| Always-Accept-Referenzlauf | Verifiziert: Makespan 68 |
| CSV-Export | Verifiziert |
| Visualisierungsprogramm | Erfolgreich ausgeführt |
| Einzelschritt mit Action 0 | Verifiziert |
| Vollständige SPT-/MWR-Controller | Nicht validiert; zurückgestellt |
| GNN-Inferenz und Solver-Benchmark | Nachfolgende Module |
| Stochastische Ausführung und Robustheit | Nachfolgende Module |

## 16. Referenzen

- JobShopLab: https://github.com/proto-lab-ro/jobshoplab
- JobShopLab-Dokumentation: https://proto-lab-ro.github.io/jobshoplab/
- Unified Graph RL JSSP: https://github.com/proto-lab-ro/unified-graph-rl-jssp
- Gymnasium: https://gymnasium.farama.org/
- uv: https://docs.astral.sh/uv/
- Projektinterne Referenzen: `Module_01_Development_Environment_DE.md`, `Module_02_Git_and_GitHub_DE.md`, `External_Repository_Versions.md`.

Die experimentellen Messwerte stammen aus den lokal ausgeführten Programmen und den dokumentierten Terminalausgaben. Nicht ausgeführte Erweiterungen und nicht verifizierte interne Implementierungsdetails sind ausdrücklich als solche gekennzeichnet.
