# Module 05 – GNN-Architektur und Inferenzoptimierung

## Industrial AI Scheduling

**Themenbereich:** Graph Neural Networks, Reinforcement Learning, CPU-Inferenz, Profiling, statisches Graph-Caching und reproduzierbare Laufzeitmessungen  
**Stand:** 06.12.2026

## 1. Zielsetzung und Abgrenzung

Aufbauend auf Module 04 wird eine vortrainierte GNN-Strategie für das deterministische Job-Shop Scheduling Problem (JSSP) untersucht. Das Ziel ist zunächst das Verständnis der Architektur und anschließend eine schnellere, funktional äquivalente Ausführung auf der CPU. Die Gewichte bleiben unverändert; es findet kein erneutes Training statt.

- Modellpaket, Beobachtungen, Graphstruktur, GIN-Encoder und Actor analysieren.
- Den Übergang von einer Beobachtung zur Scheduling-Entscheidung nachvollziehen.
- Laufzeitmessungen durch getrennte Profiling-Experimente erklären.
- Die Inferenz von nicht benötigter Trainingsinfrastruktur entkoppeln.
- Statische Kanten und Maschinenzuordnungen pro Instanz wiederverwenden.
- Die Übereinstimmung der Entscheidungen und Zeitpläne experimentell überprüfen.
- Größere Instanzen bis 50 × 50 und eine fortsetzbare Versuchsverwaltung untersuchen.

Dieses Modul untersucht die Konstruktion eines statischen Zeitplans, nicht die tatsächliche Ausführung in einer Fabrik. Die Laufzeitoptimierung ist von der Optimierung der Makespan zu unterscheiden.

## 2. Forschungssoftware und Reproduzierbarkeit

Externe Forschungssoftware: [unified-graph-rl-jssp](https://github.com/proto-lab-ro/unified-graph-rl-jssp).

Wissenschaftlicher Kontext: *Scalable Production Scheduling: Linear Complexity via Unified Homogeneous Graphs*, [arXiv:2604.23841](https://arxiv.org/abs/2604.23841). Die lineare Kantenzahl der vereinheitlichten Darstellung darf nicht mit einer linearen Laufzeit des gesamten autoregressiven Lösungsverfahrens verwechselt werden.

| Komponente | Beobachtete Konfiguration |
|---|---|
| Betriebssystem | Ubuntu 22.04 unter WSL2 |
| CPU | AMD Ryzen 7 PRO 6850U, 8 Kerne / 16 logische Threads |
| Python | 3.12.16 |
| uv | 0.13.12 |
| PyTorch | 2.7.1+cu126 |
| PyTorch Geometric | 2.6.1 |
| TorchRL / TensorDict | 0.10.0 / 0.10.0 |
| Gerät | CPU; CUDA nicht verfügbar |
| Modellpaket | `examples/20x20_model.tar.gz` |

Die angegebenen Versionen stammen aus der lokalen Untersuchung. Der Trainings-Commit im Modellmanifest ist nicht automatisch mit dem Checkout-Commit identisch.

```bash
cd ~/projects/industrial-ai-scheduling/external/unified-graph-rl-jssp
uv sync --locked --python 3.12.16
git rev-parse HEAD
git status --short
sha256sum examples/20x20_model.tar.gz
```

Für die endgültige Reproduzierbarkeit sind Checkout-Revision, Modell-Hash und lokale Ergebnisdateien gemeinsam zu archivieren. Die Forschungssoftware bleibt unter `external/`; eigene Skripte und Dokumentation liegen im übergeordneten Projekt.

### 2.1 Quellcode-Navigation

| Datei relativ zum externen Repository | Funktion |
|---|---|
| `src/jssp_core/schedule/jssp.py` | Zustand, zulässige Aktionen, Zeitplan, Lower Bounds |
| `src/jssp_core/observation_providers/jssp.py` | Knotenmerkmale, Kanten, Normalisierung |
| `src/jssp_core/environments/jssp.py` | Scheduling-Umgebung |
| `src/jssp_gnn/environments/jssp.py` | Graph-/Tensor-Schnittstelle |
| `src/jssp_gnn/modules/GINEncoder.py` | GIN-Message-Passing |
| `src/jssp_gnn/modules/graph_matrix.py` | Feature Extractor und Actor |
| `src/jssp_gnn/utils/tensor_ops.py` | Kombination lokaler und globaler Merkmale |
| `src/jssp_gnn/solver/gnn_solver.py` | Modellladen und Solver-Integration |
| `examples/inference.py` | Beispiel für den öffentlichen Solver-Aufruf |

Die Architekturbeschreibung und Cache-Voraussetzungen wurden anhand des bereitgestellten Quellcodearchivs sowie der Experiment-Skripte 07–11c überprüft. Die numerischen Messwerte stammen aus den protokollierten lokalen Ausführungen; die vollständigen lokalen CSV-Dateien zu Module 05 liegen für diese Dokumentation nicht vor.

## 3. Experiment 01 – Modellpaket und Konfiguration

Skript: `experiments/gnn/01_inspect_model_package.py`.

Das Paket ist rund 190,62 KiB groß und enthält unter anderem `policy_module_final.pt` (107771 Bytes), `best_model.pt` (109237 Bytes), Konfigurationen und ein Manifest. Das Manifest nennt den Trainings-Commit `43704b37a9175b2250821af9d428db639078bbe2`, Branch `master`, und einen nicht sauberen Arbeitsbaum (`dirty=true`). Die vollständigen Trainingslogs sind nicht Bestandteil des Pakets. Eine vollständige Reproduktion des ursprünglichen Trainings ist damit nicht allein aus dem Modellpaket möglich.

| Parameter | Konfiguration |
|---|---|
| Trainingsinstanz | 20 × 20 |
| Generierung | random_uniform; Bearbeitungszeiten 1–99 |
| Observation Provider | `lb_bipartite_non_overlapping_gnn` |
| Observation Type | `graph_matrix` |
| Normalisierung | `operation` |
| Self-loops | false |
| Aktionsraum | operation |
| GIN hidden_dim / k_layers | 64 / 2 |
| PPO total_frames | 32 000 000 |
| frames_per_batch / sub_batch_size | 1600 / 1600 |
| num_epochs | 1 |
| Lernrate | 0,0005 |
| gamma / lambda | 0,995 / 1 |
| clip_epsilon | 0,3 |
| entropy_eps | 0,001 |
| critic_coef | 0,5 |
| max_grad_norm | 0,5 |
| Reward Mixer | operation_lower_bound_spread_normalized + negative_sparse_makespan |
| Reward-Gewichte | 0,2 / 1 |
| Evaluationsreferenz | FDD/MWR |

Die Reward-Konfiguration enthält zusätzlich Skalierungsparameter. Diese Tabelle dokumentiert die Paketkonfiguration, nicht den Nachweis der tatsächlich vollständig ausgeführten Trainingsschritte.

Der Solver nutzt eine verzögerte Initialisierung: Nach `from_package()` ist `policy_module` zunächst `None`; beim ersten konkreten Solve wird die Policy für die Umgebung geladen. Die beobachtete Paketinitialisierung dauerte 16,303 ms, ohne vollständiges Laden der Policy.

```python
from jssp_gnn.solver import GnnMatrixSolver
from jssp_core.instances.jssp import get_ft06_instance

solver = GnnMatrixSolver.from_package("examples/20x20_model.tar.gz", device="cpu")
instance = get_ft06_instance()
schedule = solver.solve(instance)
```

## 4. Experiment 02 – Observation und Action Mask

Skript: `02_inspect_observation.py`.

FT06 besteht aus sechs Jobs mit je sechs Operationen auf sechs Maschinen. Die Instanz besitzt 36 Operationsknoten und sechs Maschinenknoten. Das Tupel einer Operation enthält Maschinen-ID und Bearbeitungsdauer.

| Tensor | Dimension FT06 | Typ / Bedeutung |
|---|---|---|
| node_feats | 42 × 5 | float32; dynamische Knotenmerkmale |
| edge_index | 2 × 102 | int64; gerichtete Kanten |
| mask | 36 | bool; zulässige nächste Operationen |

### 4.1 Merkmalsdefinition

| Index | Operationsknoten | Maschinenknoten |
|---|---|---|
| 0 | normalisierte untere Schranke der Fertigstellungszeit | 0 vor Normalisierung |
| 1 | bereits eingeplant (0/1) | 0 |
| 2 | 0 | Anteil eingeplanter Operationen der Maschine |
| 3 | 1 | 0 |
| 4 | 0 | 1 |

Der im Quellcode als Utilization bezeichnete Maschinenwert ist **Planungsfortschritt**, keine physische zeitbezogene Maschinenauslastung. Ebenso bedeutet `scheduled` eingeplant, nicht bereits real ausgeführt.

Bei der gewählten Normalisierung wird der gesamte LB-Vektor einschließlich der zunächst nullwertigen Maschinenknoten transformiert. Für nichtnegative Werte verwendet die Implementierung als untere Grenze -1 und als obere Grenze das positive Maximum (sonst 1). Im initialen FT06 beträgt das Maximum 47. Daraus folgt `(LB + 1) / 48`. Ein Maschinenknoten hat daher initial in Spalte 0 den Wert 1/48, nicht null.

Beispiel: Operationsknoten 0 = `[0.041667, 0, 0, 1, 0]`. Maschinenknoten initial = `[0.020833, 0, 0, 0, 1]`.

Die initial zulässigen Aktionen sind `[0, 6, 12, 18, 24, 30]`. Nach `schedule.schedule_job(0)` wird Operation (0,0) auf Maschine 2 von Zeit 0 bis 1 eingeplant. Die Maske wird zu `[1, 6, 12, 18, 24, 30]`. In diesem konkreten Übergang ändern sich der Status von Knoten 0 und der Fortschritt von Maschinenknoten 38 auf 1/6. Die Kanten bleiben unverändert.

## 5. Experiment 03 – Vereinheitlichte Graphstruktur

Skript: `03_inspect_graph.py`.

Der Graph enthält gerichtete Job-Präzedenzkanten und bidirektionale Operation-Maschine-Kanten. Die Maschinenknoten repräsentieren gemeinsame Ressourcen. Für FT06 wurden 30 Präzedenzkanten und je 36 Kanten in den beiden Richtungen zwischen Operationen und Maschinen beobachtet. Es gibt keine expliziten Self-loops und keine doppelten Kanten. GIN berücksichtigt den eigenen Knoten separat in seiner Aggregation.

Maschine 2 (Knoten 38) verbindet die Operationsknoten 0, 7, 12, 20, 24 und 35. Zwei Operationen derselben Maschine können damit über zwei Message-Passing-Schritte Informationen austauschen.

Für n Jobs mit je m Operationen und genau einem Besuch jeder Maschine gilt bei dieser Konfiguration:

- Operationsanzahl N = n × m.
- Knotenzahl V = N + m.
- Kantenzahl E = n(m − 1) + 2nm.
- Vergleichsmodell mit gerichteten vollständigen Ressourcenkonflikt-Kanten: E_clique = n(m − 1) + mn(n − 1).

| Jobs × Maschinen | Operationen | Knoten | Unified Edges | Clique Edges |
|---|---:|---:|---:|---:|
| 6 × 6 | 36 | 42 | 102 | 210 |
| 10 × 10 | 100 | 110 | 290 | 990 |
| 15 × 15 | 225 | 240 | 660 | 3360 |
| 20 × 20 | 400 | 420 | 1180 | 7980 |
| 30 × 20 | 600 | 620 | 1770 | 17970 |
| 50 × 50 | 2500 | 2550 | 7450 | 124950 |

Die Formeln gelten für diese konkrete Graphkonfiguration, nicht für beliebige flexible oder dynamische Job-Shops.

Erzeugte Graphvisualisierungen: `ft06_unified_graph.png` und `ft06_machine_2_neighborhood.png` unter `figures/gnn/`.

## 6. Experiment 04 – GIN und Actor

Skript: `04_inspect_network.py`.

```mermaid
flowchart TD
    X[Node features V x 5] --> G1[GIN layer 1: V x 64]
    E[Edge index 2 x E] --> G1
    G1 --> G2[GIN layer 2: V x 64]
    E --> G2
    G2 --> P[Global mean pooling: 64]
    G2 --> O[Operation embeddings: N x 64]
    P --> C[Concatenate: N x 128]
    O --> C
    C --> A[Actor: 128 - 64 - 64 - 1]
    A --> M[Action mask and deterministic argmax]
```

Für einen Knoten v lautet die GIN-Aggregation schematisch:

$$h_v^{(l+1)}=\mathrm{MLP}_l\left((1+\epsilon_l)h_v^{(l)}+\sum_{u\in\mathcal N_{in}(v)}h_u^{(l)}\right).$$

Jede GIN-Schicht besteht aus zwei linearen Transformationen mit ReLU. Die Eingabedimension ist in der ersten Schicht 5, in der zweiten 64. Die globale Repräsentation entsteht durch Mean Pooling über alle Knoten, einschließlich Maschinenknoten.

$$g=\frac{1}{V}\sum_{v=1}^{V}h_v^{(2)},\qquad z_i=f_\theta([h_i^{(2)};g]).$$

Der Actor benutzt dieselben Gewichte für jede Operation. Seine Schichten sind Linear(128,64), Tanh, Linear(64,64), Tanh und Linear(64,1). Maschinenknoten erhalten keine eigenen Operationsaktionen.

| Komponente | Parameter |
|---|---:|
| GIN 1 | 4544 |
| GIN 2 | 8320 |
| Actor Head | 12481 |
| Gesamte untersuchte Inferenz-Policy | 25345 |

Die Anzahl bezieht sich auf die geladene Actor-Policy, nicht auf alle Komponenten eines vollständigen PPO-Trainingssystems einschließlich Critic.

Die im lokalen Lauf beobachteten initialen FT06-Logits sind:

| Aktion | Logit | Maskierte Wahrscheinlichkeit |
|---|---:|---:|
| 0 | 33.616192 | 0.176428 |
| 6 | 33.521843 | 0.160543 |
| 12 | 33.575951 | 0.169469 |
| 18 | 33.540207 | 0.163518 |
| 24 | 33.543331 | 0.164030 |
| 30 | 33.555340 | 0.166012 |

Die manuell berechnete deterministische Aktion 0 stimmt mit der offiziellen Policy überein. Maskierte ungültige Aktionen erhalten Wahrscheinlichkeit null. Eine hohe Wahrscheinlichkeit ist keine Garantie für einen global optimalen Zeitplan.

## 7. Experimente 05–06 – Solver und Entscheidungsverlauf

Skripte: `05_run_pretrained_model.py`, `06_trace_gnn_decisions.py`.

Die offizielle Inferenz nutzt `GnnMatrixSolver.solve(instance)`. Für die Analyse einzelner Schritte werden private Schnittstellen verwendet; diese können sich bei späteren Upstream-Versionen ändern.

```python
from torchrl.envs.utils import ExplorationType, set_exploration_type
import torch

env = solver._create_not_random_env(instance)
try:
    solver._load_model(env)
    policy = solver.policy_module
    policy.eval()
    td = env.reset()
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        while not td["done"].item():
            td = policy(td)
            td = env.step(td)["next"]
finally:
    env.close()
```

Die Umgebung erzeugt Knotenmerkmale, Kanten und Maske. Die Policy ergänzt Logits und Aktion. Der Environment-Step aktualisiert den Schedule und erzeugt die nächste Beobachtung sowie Reward und Terminierungsinformationen.

Bei einem deterministischen JSSP mit fester Maschinenzuordnung wird die nächste Operation eines Jobs eingeplant. Die früheste Startzeit im verwendeten Append-Scheduling ist das Maximum aus Job- und Maschinenbereitschaftszeit. Die Reihenfolge der GNN-Entscheidungen ist nicht identisch mit der chronologischen Reihenfolge realer Maschinenstarts.

Erste zehn protokollierte FT06-Entscheidungen:

| Schritt | Aktion | Job / Operation | Maschine | Start | Ende |
|---|---:|---|---:|---:|---:|
| 1 | 0 | J0/O0 | 2 | 0 | 1 |
| 2 | 30 | J5/O0 | 1 | 0 | 3 |
| 3 | 24 | J4/O0 | 2 | 1 | 10 |
| 4 | 12 | J2/O0 | 2 | 10 | 15 |
| 5 | 6 | J1/O0 | 1 | 3 | 11 |
| 6 | 18 | J3/O0 | 1 | 11 | 16 |
| 7 | 1 | J0/O1 | 0 | 1 | 4 |
| 8 | 31 | J5/O1 | 3 | 3 | 6 |
| 9 | 32 | J5/O2 | 5 | 6 | 15 |
| 10 | 25 | J4/O1 | 1 | 16 | 19 |

Vollständige protokollierte Aktionssequenz:

```text
0,30,24,12,6,18,1,31,32,25,13,7,19,2,33,26,20,8,14,3,21,27,15,34,28,16,35,4,9,22,5,29,17,10,23,11
```

Der spätere Standardinstanzen-Benchmark in Module 06.1 bestätigt für FT06 einen Makespan von 59 für beide GNN-Versionen. Der bekannte optimale Wert ist 55; der relative Abstand beträgt 7,27 %. Die ursprünglich ausgeführte zufällige 6×6-Beispielinstanz mit Makespan 60 ist davon zu unterscheiden.

Entscheidungsdaten werden in `ft06_gnn_decision_trace.csv` und Kandidatenbewertungen in `ft06_gnn_candidate_scores.csv` vorgesehen. Die Übereinstimmung mit SPT, MWR und EST auf derselben GNN-Trajektorie ist eine lokale Aktionsanalyse, kein Vergleich vollständig unabhängig erzeugter Zeitpläne.

## 8. Experiment 07 – CPU-Threads und Candidate-only Actor

Skript: `07_analyze_inference.py`.

Die drei Modi unterscheiden sich wie folgt:

- `original`: offizielle Policy einschließlich Wahrscheinlichkeits-/TensorDict-Wrapper.
- `candidate`: direkter Feature Extractor und Actor nur für zulässige Operationen; deterministisches Argmax.
- `candidate_skip`: zusätzlich keine GNN-Auswertung, wenn genau eine Aktion zulässig ist.

Die GIN-Schichten und das globale Pooling werden im Candidate-Modus weiterhin für den gesamten Graphen ausgeführt. Nur der Actor wertet weniger Operationen aus. Der Vergleich mit `original` umfasst zusätzlich die Entfernung des probabilistischen Wrappers und isoliert daher den Candidate-Effekt noch nicht vollständig.

Testdesign: drei Größen, Seed 42, sechs Thread-Konfigurationen, drei Modi, standardmäßig drei Wiederholungen. Die expliziten Thread-Einstellungen verwenden einen Inter-op-Thread; `default` übernimmt die vorhandenen PyTorch-Einstellungen. Die 54 protokollierten Konfigurationen melden `sequence_match=True`.

### 8.1 Gemessene Medianlaufzeiten (ms)

| Threads | 6×6 Original | Candidate | Skip | 10×10 Original | Candidate | Skip | 20×20 Original | Candidate | Skip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51.407 | 38.287 | 39.257 | 161.086 | 133.026 | 131.715 | 1174.567 | 1024.235 | 1014.270 |
| 2 | 55.974 | 39.770 | 44.685 | 200.067 | 164.541 | 149.188 | 1280.424 | 1047.537 | 1019.995 |
| 4 | 66.112 | 53.431 | 52.677 | 182.959 | 153.922 | 160.001 | 1421.555 | 1116.880 | 1125.776 |
| 8 | 62.315 | 51.531 | 52.900 | 196.672 | 175.683 | 174.531 | 1307.191 | 1144.015 | 1227.247 |
| 16 | 73.652 | 61.691 | 62.835 | 461.703 | 538.088 | 500.259 | 2858.284 | 2806.204 | 2684.761 |
| default | 59.620 | 56.931 | 55.135 | 211.634 | 186.108 | 187.696 | 2248.305 | 1282.321 | 1308.430 |

Ein Thread erzielt in diesen Messungen die jeweils besten Laufzeiten. Kleine Tensoroperationen können durch Thread-Synchronisation und Parallelisierungsaufwand langsamer werden; diese Erklärung ist plausibel, aber nicht separat hardwareseitig nachgewiesen. Für 20×20 sinkt die Laufzeit von default/original auf 1-thread/candidate_skip um rund 54,9 % (2,22-fache Beschleunigung). Die folgenden Experimente verwenden daher einen Thread.

## 9. Experiment 08 – Visualisierung

Skript: `08_visualize_schedule.py`.

Die tatsächlich bereitgestellten 18 Grafiken umfassen Laufzeiten, Speedup und Komponenten-Profiling für die sechs Thread-Einstellungen. Das Skript kann bei vorhandenen Trace-Dateien zusätzlich Gantt-Diagramm, Animation, Maschinenauslastung, Kandidatenanzahl, partielle Makespan und Aktionswahrscheinlichkeiten erzeugen. Nicht alle dieser zusätzlichen Dateien wurden für diese Dokumentation bereitgestellt.

Beispiel für die erwarteten Projektpfade:

- `figures/gnn/gnn_runtime_threads_1.png`
- `figures/gnn/gnn_speedup_threads_1.png`
- `figures/gnn/gnn_profile_1.png`

Profiling und reguläre Benchmark-Messungen sind getrennt zu interpretieren. Die Instrumentierung verursacht selbst Laufzeitaufwand.

## 10. Experiment 09 – Profiling der Umgebung

Skript: `09_profile_environment.py`.

Ziel ist die Unterscheidung zwischen tatsächlicher Zustandsänderung und infrastrukturellem Aufwand. Verschachtelte Aufrufe werden separat instrumentiert, um inklusive und exklusive Zeiten zu unterscheiden. Die folgenden Werte sind die protokollierten exklusiven Komponentenwerte für 20×20, Seed 42, ein Thread.

| Komponente | Zeit (ms) | Anteil an gemessener Environment-Zeit (%) |
|---|---:|---:|
| provider._build_edge_index | 149.979 | 20.60 |
| provider._build_node_features | 122.498 | 16.55 |
| torchrl.step | 108.737 | 14.64 |
| graph._step | 107.772 | 14.56 |
| schedule.get_operations_on_machine | 99.861 | 13.89 |
| schedule.copy | 43.207 | 5.84 |
| schedule.get_operation_lower_bounds | 40.900 | 5.53 |
| schedule.get_valid_operation_mask | 19.723 | 2.69 |
| provider._normalize_by_all_operations | 17.258 | 2.33 |
| graph._convert_observation | 5.760 | 0.78 |
| core.step | 4.547 | 0.62 |
| schedule.schedule_job | 4.288 | 0.58 |
| core._calculate_reward | 1.822 | 0.25 |
| provider.get_observation | 1.613 | 0.22 |
| schedule.flat_index_to_job_op | 1.474 | 0.20 |
| core.action_masks | 1.255 | 0.17 |
| core._get_info | 0.919 | 0.12 |
| core._get_obs | 0.782 | 0.11 |
| schedule.get_makespan | 0.665 | 0.09 |
| schedule.get_earliest_start_time | 0.616 | 0.09 |
| schedule.is_complete | 0.472 | 0.06 |

Die separat aggregierten Anteile sind nicht zwingend exakt additiv. Edge-Aufbau und Maschinenabfrage entsprechen zusammen rund 34,49 % der protokollierten Environment-Anteile, nicht 34,49 % der gesamten Solver-Laufzeit.

| Größe | Baseline (ms) | Instrumentierter Lauf (ms) |
|---|---:|---:|
| 6×6 | 85.999 | 53.226 |
| 10×10 | 169.679 | 176.370 |
| 20×20 | 1179.392 | 1429.895 |

Die Schwankung bei 6×6 zeigt, dass Messrauschen und Warm-up-Effekte zu berücksichtigen sind. Die Profiling-Ergebnisse begründen die folgenden Optimierungen, beweisen aber keine exakte kausale Zerlegung ihrer Laufzeitgewinne.

## 11. Experiment 10 – Lightweight Inference Architecture

Skript: `10_lightweight_inference.py`.

Die Inferenz benötigt weder die Berechnung eines Trainingsrewards noch die vollständige TorchRL-Übergangsstruktur. Bei identischem Schedule und Observation Provider kann der deterministische Planungsloop direkt ausgeführt werden.

```mermaid
flowchart LR
    S[Schedule] --> O[Observation Provider]
    O --> G[GIN and pooling]
    G --> A[Candidate Actor]
    S --> M[Valid action mask]
    M --> A
    A --> D[Argmax]
    D --> U[Schedule update]
    U --> S
```

Der direkte Übergang nutzt `flat_index_to_job_op`, `schedule_job`, `get_observation` und `get_valid_operation_mask`. Die Optimierung umgeht Trainingswrapper, Reward-Berechnung und unnötige Schedule-Kopien. Sie ersetzt nicht die ursprüngliche mathematische Scheduling-Logik.

### 11.1 Ablationsstudie: gemessene Medianlaufzeiten (ms)

| Modus | 6×6 | 10×10 | 20×20 |
|---|---:|---:|---:|
| original | 60.624 | 167.725 | 1460.046 |
| direct_full_actor | 44.990 | 149.916 | 1276.991 |
| candidate_actor | 41.061 | 135.509 | 1169.456 |
| lightweight_full | 24.270 | 93.919 | 1004.225 |
| lightweight_candidate | 23.121 | 90.284 | 849.819 |
| lightweight_candidate_skip | 23.127 | 85.863 | 884.413 |

Alle 18 protokollierten Konfigurationen melden dieselbe Aktionssequenz wie die Referenz. Die beste Beschleunigung beträgt 2,62× bei 6×6, 1,95× bei 10×10 und 1,72× bei 20×20.

Bei 20×20 ergibt `original` → `direct_full_actor` 12,54 % Zeitreduktion. Der zusätzliche Übergang `direct_full_actor` → `candidate_actor` reduziert um 8,42 %. `direct_full_actor` → `lightweight_full` spart 21,36 %. Innerhalb der leichten Umgebung spart Candidate-only weitere 15,38 %. Die relativen Reduktionen haben unterschiedliche Bezugsgrößen und sind nicht zu addieren.

Single-candidate Skip bringt keinen stabilen Vorteil. Daher wird in Experiment 11 der Modus `lightweight_candidate` ohne Skip als Referenz für die Cache-Optimierungen gewählt.

## 12. Experiment 11 – Static Graph Caching

Skript: `11_cached_graph_inference.py`.

### 12.1 Voraussetzung und Quellcodebefund

Die Methode `_build_edge_index` erzeugt die Präzedenzkanten sowie die festen Operation-Maschine-Verbindungen aus `schedule.instance`. Die Methode `get_operations_on_machine` durchläuft alle Operationen und vergleicht ihre Maschinen-ID. Die Methode `_build_node_features` ruft diese Maschinenabfrage für jede Maschine auf und berechnet aus dem aktuellen Schedule den Planungsfortschritt.

Somit sind die Topologie und die Maschinenzuordnung für eine feste JSSP-Instanz statisch, die Knotenmerkmale und die Aktionsmaske jedoch dynamisch. Die Cache-Lebensdauer ist an eine einzelne neu initialisierte Instanz gebunden.

### 12.2 Edge Index Cache

```python
cached_edges = edges

# Inside the scheduling loop:
x = torch.from_numpy(provider._build_node_features(schedule))
edges = cached_edges
```

Das initiale Kanten-Tensorobjekt stammt aus der regulären Reset-Beobachtung. Es wird unverändert wiederverwendet, einschließlich Kantenreihenfolge, Form und Datentyp. Die dynamischen Merkmale werden weiterhin neu berechnet. Der ursprüngliche Aufruf zur erneuten Kantenerzeugung wird tatsächlich umgangen.

### 12.3 Machine Mapping Cache

```python
mapping = [[] for _ in range(schedule.num_machines)]
for j, job_ops in enumerate(schedule.instance):
    for o, (m, _) in enumerate(job_ops):
        mapping[m].append((j, o))

def cached_operations(machine_id):
    if not 0 <= machine_id < len(mapping):
        raise ValueError("Invalid machine ID")
    return mapping[machine_id]

schedule.get_operations_on_machine = cached_operations
```

Das instanzbezogene Monkey Patching verändert weder die Klasse noch die Dateien der externen Forschungssoftware. Die Listen werden von der untersuchten Feature-Berechnung nur gelesen. Für andere Aufrufer, die diese Listen verändern könnten, wäre ein solcher Cache nicht ohne weitere Schutzmaßnahmen geeignet.

### 12.4 Komplexitätsbetrachtung

Bei N Operationen und m Maschinen kostet eine vollständige Abfrage aller Maschinen durch wiederholte Vollscans O(mN). Bei N Planungsentscheidungen ergibt sich näherungsweise O(mN²) allein für diese Suchoperationen. Der Cache-Aufbau benötigt O(N+m); nach dem Aufbau bleiben die dynamischen Fortschrittsberechnungen und andere Beobachtungsbestandteile erhalten.

| Größe | N | Theoretische Maschinen-ID-Vergleiche pro vollständiger Beobachtung | Bei N Beobachtungen |
|---|---:|---:|---:|
| 6×6 | 36 | 216 | 7776 |
| 10×10 | 100 | 1000 | 100000 |
| 20×20 | 400 | 8000 | 3200000 |
| 30×20 | 600 | 12000 | 7200000 |
| 50×50 | 2500 | 125000 | 312500000 |

Dies sind theoretische Schleifenvergleiche unter vereinfachten Annahmen, keine gemessenen CPU-Instruktionen. Initialisierung und zusätzliche Beobachtungen sind nicht berücksichtigt. Die GIN-Inferenz selbst bleibt vollständig erhalten; es werden keine Embeddings gecacht.

### 12.5 Versuchsdesign und Messgrenzen

Fünf Modi: `original`, `lightweight_candidate`, `cached_edge`, `cached_machine`, `combined_cache`. Seed 42, ein Intra-op- und ein Inter-op-Thread, fünf Wiederholungen pro Modus. Die Reihenfolge der Modi wird pro Wiederholung rotiert, um systematische Reihenfolgeeffekte zu reduzieren. Die Validierung wird getrennt von den regulären Timings durchgeführt.

Der gemessene Inferenzloop beginnt nach Modellladen, Umgebungserstellung und Reset. Der zusätzliche Maschinen-Cache-Aufbau und die Übernahme des initialen Edge-Tensors sind enthalten; der ursprüngliche Aufbau des initialen Edge-Tensors im Reset ist ausgeschlossen. Die abschließende Zeitplanvalidierung ist ebenfalls nicht Teil dieses Timings. Die Werte sind deshalb keine vollständigen End-to-End-Deployment-Latenzen.

### 12.6 Messergebnisse (Median, ms)

| Größe | Original | Lightweight | Edge Cache | Machine Cache | Combined Cache |
|---|---:|---:|---:|---:|---:|
| 6×6 | 48.971 | 21.510 | 22.374 | 20.880 | 20.590 |
| 10×10 | 155.352 | 81.053 | 72.025 | 74.786 | 65.437 |
| 20×20 | 1414.507 | 798.606 | 688.479 | 740.866 | 541.549 |
| 30×20 | 2709.000 | 1685.707 | 1296.340 | 1507.967 | 1148.563 |
| 50×50 | 39583.780 | 30312.962 | 23689.134 | 22151.223 | 15762.266 |

Die ersten drei Größen stammen aus Experiment 11; die letzten beiden aus dem abgeschlossenen Lauf von Experiment 11c. Die Messungen wurden nicht alle innerhalb desselben Prozesses durchgeführt. Für 50×50 enthält der unbereinigte Lightweight-Median eine Messserie mit einer dokumentierten Prozesspause (siehe Abschnitt 13).

| Größe | Gesamt-Speedup | Gesamtreduktion | Edge-Reduktion vs. Lightweight | Machine-Reduktion vs. Lightweight | Combined-Reduktion vs. Lightweight |
|---|---:|---:|---:|---:|---:|
| 6×6 | 2.378× | 57.95% | -4.02% | 2.93% | 4.28% |
| 10×10 | 2.374× | 57.88% | 11.14% | 7.73% | 19.27% |
| 20×20 | 2.612× | 61.71% | 13.79% | 7.23% | 32.19% |
| 30×20 | 2.359× | 57.60% | 23.10% | 10.54% | 31.86% |
| 50×50 | 2.511× | 60.18% | 21.85% | 26.92% | 48.00% |

Bei 50×50 sinkt die Laufzeit von 39,584 auf 15,762 Sekunden; die Gesamtreduktion beträgt rund 60,18 %. Die reine Cache-Reduktion gegenüber Lightweight liegt nach Bereinigung der pausierten Messung bei rund 47,75 %. Damit steigt der relative Cache-Nutzen im Größenvergleich insgesamt, aber nicht streng monoton. Die Gesamtbeschleunigung liegt über alle fünf Größen zwischen 2,36× und 2,61×. Die Daten stützen einen Skalierungsvorteil im beobachteten Bereich; sie belegen keine allgemeine asymptotische Komplexitätsklasse oder Echtzeitgarantie.

## 13. Experimente 11b/11c – Skalierung und Checkpoint/Resume

### 13.1 Erster Erweiterungslauf

`11b_cached_graph_scalability_fixed.py` erweitert den Test auf 30×20 und 50×50 und verwendet neue Zeitstempelverzeichnisse. Der erste 30×20-Lauf wurde vollständig abgeschlossen:

| Original | Lightweight | Edge Cache | Machine Cache | Combined Cache |
|---:|---:|---:|---:|---:|
| 2282.852 | 1552.090 | 1259.034 | 1375.109 | 1023.158 |

Alle Werte in ms. Die Aktionssequenzen stimmen laut Protokoll überein. Bei 50×50 wurde die dritte Wiederholung im Edge-Cache-Modus per Ctrl+C unterbrochen. Der Stacktrace zeigt `_build_node_features` → `get_operations_on_machine`. Dies ist mit dem Profiling-Befund vereinbar. Es handelt sich nicht um einen algorithmischen Fehler.

Da 11b erst nach Abschluss einer gesamten Instanz speichert, waren die zehn bereits gemessenen 50×50-Laufzeiten nicht durch das Protokoll rekonstruierbar.

### 13.2 Fortsetzbarer Benchmark

`11c_cached_graph_resume.py` speichert jede abgeschlossene Messung atomar. Der Primärschlüssel enthält Größe, Seed, Threads, Wiederholung und Modus. Das Programm prüft doppelte Schlüssel, positive Laufzeiten und die gespeicherten Übereinstimmungsfelder. Konfiguration, Modellpaket-Hash und Skript-Hash werden gespeichert. Die Vorabvalidierung wird in einer instanzspezifischen JSON-Datei dokumentiert und kann bei unveränderter Konfiguration wiederverwendet werden.

```mermaid
flowchart TD
    A[Read checkpoint CSV] --> B[Identify missing keys]
    B --> C{Any missing?}
    C -->|No| H[Write summary]
    C -->|Yes| D[Load or create validation reference]
    D --> E[Run one missing experiment]
    E --> F[Verify sequence and schedule]
    F --> G[Atomic CSV replacement]
    G --> B
```

```python
# Conceptual pattern
for key in requested_experiments:
    if key in completed:
        continue
    result = run_experiment(key)
    verify(result)
    rows.append(result)
    save_checkpoint_atomically(rows)
```

Beim tatsächlich abgeschlossenen 11c-Lauf meldete der Status zunächst 0/25 für beide Größen. Die ursprüngliche 30×20-Serie wurde deshalb erneut gemessen. Die Ausgabepfade im Abschlussprotokoll zeigen auf das Projektwurzelverzeichnis; vermutlich wurde ein falscher oder leerer relativer Verzeichnispfad übergeben. Die genaue Ursache ist nicht nachgewiesen. Beide Größen wurden anschließend mit je 25 erfolgreich gespeicherten Ergebnissen abgeschlossen. Das Protokoll demonstriert die inkrementelle Speicherung; ein tatsächlicher Neustart mit erfolgreichem Überspringen bereits gespeicherter Messungen wurde in diesem Lauf nicht beobachtet.

### 13.3 Rohmessungen 30×20 (ms)

| Repeat | Original | Lightweight | Edge Cache | Machine Cache | Combined |
|---|---:|---:|---:|---:|---:|
| 1 | 2457.577 | 1636.231 | 1273.909 | 1411.971 | 1148.563 |
| 2 | 2636.813 | 1516.520 | 1296.340 | 1643.157 | 1351.657 |
| 3 | 2986.508 | 1824.177 | 1525.078 | 1507.967 | 1325.972 |
| 4 | 2802.510 | 1687.763 | 1293.150 | 1751.985 | 1090.518 |
| 5 | 2709.000 | 1685.707 | 1303.552 | 1423.486 | 1049.086 |

### 13.4 Rohmessungen 50×50 (ms)

| Repeat | Original | Lightweight | Edge Cache | Machine Cache | Combined |
|---|---:|---:|---:|---:|---:|
| 1 | 43006.679 | 66505.159* | 23689.134 | 23305.054 | 16930.104 |
| 2 | 37159.564 | 30020.355 | 23884.409 | 22041.517 | 15762.266 |
| 3 | 39583.780 | 30312.962 | 22294.168 | 22326.190 | 16498.008 |
| 4 | 41908.311 | 34978.819 | 25072.922 | 21337.574 | 15277.247 |
| 5 | 38611.834 | 29911.406 | 22448.645 | 22151.223 | 15274.249 |

\* Während dieser Messung wurde der Prozess per Ctrl+Z angehalten und mit `fg` fortgesetzt. Die Wall-Clock-Zeit enthält daher die Pause. Diese Messung wird anhand des dokumentierten Ereignisses ausgeschlossen, nicht aufgrund ihrer numerischen Größe. Die Originaldaten bleiben unverändert.

- Unbereinigter Lightweight-Median (n=5): 30312.962 ms.
- Bereinigter Lightweight-Median (n=4): 30166.6585 ms.
- Combined Cache Median (n=5): 15762.266 ms.
- Bereinigte zusätzliche Cache-Beschleunigung: 1,914×; Zeitreduktion: 47,75 %.
- Die Original-vs.-Combined-Cache-Auswertung bleibt unverändert.

Die vier gültigen Lightweight-Messungen genügen für die explorative Auswertung, sind aber nicht gleichzusetzen mit fünf störungsfreien Wiederholungen. Für eine streng balancierte Studie wäre eine Ersatzmessung erforderlich. CPU-Frequenz und Hintergrundlast sind nicht vollständig kontrolliert.

## 14. Korrektheit und Grenzen der Äquivalenz

Die vorliegenden Skripte 11 und 11c prüfen:

1. Gültigkeit und Vollständigkeit des Zeitplans.
2. Identische Knotenmerkmale, Kanten und Masken auf den besuchten Entscheidungszuständen der Referenz.
3. Übereinstimmung der legalen Logits mit `torch.testing.assert_close`, atol=rtol=1e-5.
4. Identische ausgewählte Aktionen und komplette Aktionssequenz.
5. Identische gespeicherte Startzeiten aller Operationen.
6. Identische Reihenfolge der Maschinenzuordnungslisten im Validierungslauf.

Bei zeitgemessenen Wiederholungen werden Aktionssequenz und Zeitplan gegen die Referenz geprüft; die vollständigen Tensorvergleiche gehören zur getrennten Vorabvalidierung. Der Abschluss des 11c-Laufs ohne Validierungsfehler stützt die Äquivalenz für die getesteten Instanzen. Exakte maximale Logit-Abweichungen und lokale CSV/JSON-Inhalte müssen aus den Originaldateien nachgetragen bzw. auditiert werden; sie werden hier nicht erfunden.

Die globale Normalisierung kann sich bei einer einzelnen Scheduling-Entscheidung ändern. Eine statische Topologie bedeutet daher nicht, dass die Knotenmerkmale oder GNN-Embeddings unverändert bleiben. Die Verwendung des unveränderten Actor bei anderen Problemgrößen garantiert weder identische Lösungsqualität noch Optimalität.

## 15. Industrielle Einsatzbedingungen und weitere Forschung

| Veränderung | Statische Topologie wiederverwendbar? | Notwendige Anpassung |
|---|---|---|
| Fortschritt eines Jobs | Ja | Status, Lower Bounds und Maske aktualisieren |
| Veränderte Bearbeitungszeit | Ja, bei fester Zuordnung | Zeit- und Zustandsmerkmale aktualisieren |
| Vorübergehender Maschinenausfall | Ja, falls Kanten erhalten bleiben | Verfügbarkeit, Reparaturprognose, Ausführungsmaske |
| Neue Maschinenzuordnung | Nicht ohne Aktualisierung | Betroffene Kanten und Mapping neu erzeugen |
| Neue Jobs / entfernte Knoten | Nicht ohne Aktualisierung | Graph und Indizes aktualisieren |

Die aktuelle 5-dimensionale Beobachtung bildet Störungen, physische Restbearbeitungszeit, Reparaturen und verzögerte Zustandsinformationen nicht vollständig ab. Ein dynamischer Ausführungsadapter und gegebenenfalls ein erweitertes Training sind separate Forschungsaufgaben.

Eine spätere inkrementelle GIN-Implementierung könnte unveränderte Embeddings wiederverwenden und nur betroffene Message-Passing-Nachbarschaften neu berechnen. Wegen Maschinen-Hubs, globaler Normalisierung und Mean Pooling ist dies nicht trivial. Diese Erweiterung wurde in Module 05 nicht implementiert.

Die beschleunigte Inferenz kann als Grundlage für Rolling Horizon, Szenario-Rollouts und Solver-Portfolios dienen. Eine vollständige 50×50-Planung dauert jedoch selbst optimiert rund 15,76 Sekunden auf dem getesteten System. Daraus folgt keine harte Echtzeitfähigkeit. Der nächste Schritt ist die vergleichende Qualitäts- und Laufzeitanalyse gegenüber starken klassischen Verfahren (Module 06), anschließend die Untersuchung von Verteilungsverschiebungen und stochastischer Ausführung.

## 16. Ausführung und Ergebnisverwaltung

### 16.1 Verzeichnisstruktur

```text
experiments/gnn/
    01_inspect_model_package.py
    02_inspect_observation.py
    03_inspect_graph.py
    04_inspect_network.py
    05_run_pretrained_model.py
    06_trace_gnn_decisions.py
    07_analyze_inference.py
    08_visualize_schedule.py
    09_profile_environment.py
    10_lightweight_inference.py
    11_cached_graph_inference.py
    11b_cached_graph_scalability_fixed.py
    11c_cached_graph_resume.py
results/gnn/
    inference_performance/
    environment_profile/
    lightweight_inference/
    cached_graph_inference/
    cached_graph_scalability/
figures/gnn/
docs/modules/Module_05_GNN_Architecture_and_Inference_DE.md
```

### 16.2 Beispielbefehle

Aus dem Projektwurzelverzeichnis:

```bash
cd ~/projects/industrial-ai-scheduling
PY=external/unified-graph-rl-jssp/.venv/bin/python
"$PY" experiments/gnn/07_analyze_inference.py
"$PY" experiments/gnn/08_visualize_schedule.py
"$PY" experiments/gnn/09_profile_environment.py --threads 1
"$PY" experiments/gnn/10_lightweight_inference.py --threads 1
"$PY" experiments/gnn/11_cached_graph_inference.py --threads 1
```

Die Skripte 07, 09, 10 und 11 schreiben in feste Ausgabeverzeichnisse. Vor einem erneuten Lauf sind bestehende Resultate zu sichern, damit die historische Messserie nicht überschrieben wird. Für große Instanzen erzeugt 11b ein neues Zeitstempelverzeichnis:

```bash
"$PY" experiments/gnn/11b_cached_graph_scalability_fixed.py --sizes 30x20 50x50 --threads 1 --seeds 42 --repeats 5
```

Für die Fortsetzung wird ein **tatsächlich vorhandenes** Ausgabeverzeichnis explizit gewählt. Eine leere Variable würde durch `Path('')` als Projektwurzel interpretiert; deshalb muss der Pfad vor dem Aufruf geprüft werden.

```bash
RUN_DIR='results/gnn/cached_graph_scalability/20261206_113518_649358'
ls -lh "$RUN_DIR"
"$PY" experiments/gnn/11c_cached_graph_resume.py --output-dir "$RUN_DIR" --status
```

Nur wenn die angezeigten gespeicherten Schlüssel und die gewünschte Konfiguration korrekt sind, wird ohne `--status` fortgesetzt. Für bereits vollständig abgeschlossene Experimente ist kein erneuter Lauf erforderlich.

### 16.3 Archivierung des abgeschlossenen 11c-Laufs

Der Abschlusslauf meldete Dateien im Projektwurzelverzeichnis. Vor Git-Commit sind diese zu prüfen und gemeinsam mit Konfiguration und Validierungsreferenzen in ein neues Archivverzeichnis zu kopieren:

```bash
cd ~/projects/industrial-ai-scheduling
wc -l benchmark_resume_threads_1.csv
ls -lh benchmark_resume_threads_1.csv summary_resume_threads_1.csv resume_config_threads_1.json validation_*_threads_1.json
DEST=results/gnn/cached_graph_scalability/completed_30x20_50x50
mkdir -p "$DEST"
cp -n benchmark_resume_threads_1.csv summary_resume_threads_1.csv resume_config_threads_1.json validation_30x20_42_threads_1.json validation_50x50_42_threads_1.json "$DEST/"
ls -lh "$DEST"
```

Erwartet werden 50 Datenzeilen plus Header. Fehlende Dateien sind zunächst zu lokalisieren. Bereits vorhandene Archivdateien werden nicht überschrieben; ihre Übereinstimmung ist gegebenenfalls mit `sha256sum` zu kontrollieren. Die pausierte Messung wird in der Analyse markiert; die Roh-CSV bleibt erhalten.

## 17. Git und Veröffentlichung

Nur eigene Skripte, Dokumentation und ausgewählte reproduzierbare Ergebnisse gehören in das Projekt-Repository. Externe Modellgewichte, virtuelle Umgebungen, Cache-Ordner, persönliche Pfade und Zugangsdaten werden nicht eingecheckt. Vor der Veröffentlichung sind auch Lizenzbedingungen und etwaige Pfadangaben in CSV/JSON zu kontrollieren.

```bash
cd ~/projects/industrial-ai-scheduling
git status --short
git add docs/modules/Module_05_GNN_Architecture_and_Inference_DE.md
git add experiments/gnn/
git add results/gnn/ figures/gnn/
git diff --cached --stat
git diff --cached --check
git status --short
```

Die Verzeichnis-Staging-Befehle erst nach Sichtprüfung ausführen. Falls noch andere Module im Index liegen, diese separat behandeln. Nach Prüfung:

```bash
git commit -m "feat: optimize pretrained GNN scheduling inference and benchmark graph caching"
git push
git log -1 --oneline
git status --short
```

Die Befehle sind eine Anleitung, kein Nachweis eines bereits erfolgten Commits.

## 18. Fazit

Die Untersuchung verbindet Quellcodeanalyse, kontrollierte Ablationsstudien, Funktions-Profiling und eine schlanke Deployment-Architektur. Die beobachtete Beschleunigung der kombinierten Cache-Architektur beträgt bei den fünf untersuchten Größen rund 2,36–2,61× gegenüber der jeweils gemessenen Original-Policy. Bei 50×50 werden 2 500 Operationen in rund 15,76 Sekunden statt 39,58 Sekunden eingeplant. Die Cache-Optimierung reduziert gegenüber der bereinigten Lightweight-Baseline rund 47,75 % der Laufzeit.

Diese Ergebnisse gelten für die verwendete Hardware, das konkrete vortrainierte Modell und die getesteten deterministischen Instanzen mit Seed 42. Weitere Seeds, kontrollierte Hardwarebedingungen, vollständige End-to-End-Messungen und eine unabhängige Prüfung der Ergebnisdateien sind erforderlich, um belastbare allgemeine Aussagen über Skalierbarkeit und Deployment-Latenz zu treffen. Die Qualität der GNN-Zeitpläne wird separat in Module 06 evaluiert.
