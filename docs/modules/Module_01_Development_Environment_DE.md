# Module 01 – Einrichtung der Entwicklungsumgebung

## Industrial AI Scheduling

**Themenbereich:** Entwicklungsinfrastruktur und Reproduzierbarkeit

## 1. Zielsetzung

Ziel dieses Moduls ist der Aufbau einer modularen,
reproduzierbaren und unabhängigen Entwicklungsumgebung
für die KI-basierte industrielle Produktionsablaufplanung.

Die Entwicklungsumgebung bildet die Grundlage für:

- Industrielle Produktionssimulation
- Job Shop Scheduling Problem (JSSP)
- Diskrete Optimierung
- Graph Neural Networks (GNN)
- Reinforcement Learning (RL)
- Inferenz mit vortrainierten Modellen
- Benchmarking und experimentelle Evaluation
- Wissenschaftliche Softwareentwicklung

## 2. Referenzumgebung

| Komponente | Konfiguration |
|---|---|
| Prozessor | AMD Ryzen 7 PRO 6850U |
| CPU-Kerne | 8 |
| CPU-Threads | 16 |
| Arbeitsspeicher | 32 GB nominal |
| WSL-Arbeitsspeicher | 15 GiB |
| Linux-Distribution | Ubuntu 22.04.5 LTS |
| Linux-Umgebung | WSL2 |
| System-Python | 3.10.12 |
| Projekt-Python | 3.12.16 |
| Git | 2.34.1 |
| Paketmanager | uv 0.13.12 |
| Berechnungsplattform | CPU |

Für erste Simulationen, Modellinferenzen und kleinere
Benchmark-Experimente ist keine dedizierte GPU vorgesehen.

Umfangreiche Trainingsaufgaben können später auf
geeignete GPU-Systeme ausgelagert werden.

## 3. Überprüfung der Systemumgebung

```bash
# Check the Linux distribution
lsb_release -a

# Check Python and Git
python3 --version
git --version

# Check available CPU threads
nproc

# Check available memory
free -h

# Check filesystem capacity
df -h /
```

Die Systemumgebung wird vor der Installation zusätzlicher
Software überprüft, um potenzielle Kompatibilitätsprobleme
frühzeitig zu erkennen.

## 4. Erstellung des Projektverzeichnisses

```bash
# Create the project root directory
mkdir -p ~/projects/industrial-ai-scheduling

# Enter the project directory
cd ~/projects/industrial-ai-scheduling

# Verify the working directory
pwd
```

Das Projekt wird innerhalb des Linux-Dateisystems verwaltet.

Dadurch lassen sich unter WSL2 in der Regel effizientere
Dateizugriffe erzielen als bei der Verwendung
eingebundener Windows-Verzeichnisse.

## 5. Installation des Paketmanagers uv

### 5.1 Funktion von uv

uv ist ein Werkzeug zur Verwaltung von Python-Versionen,
virtuellen Umgebungen und Projektabhängigkeiten.

Es unterstützt:

- Installation verschiedener Python-Versionen
- Erstellung virtueller Python-Umgebungen
- Installation von Python-Paketen
- Auflösung von Projektabhängigkeiten
- Reproduzierbare Softwareumgebungen

### 5.2 Installation

```bash
# Install uv using the official installer
curl -LsSf https://astral.sh/uv/install.sh | sh

# Update the shell PATH
export PATH="$HOME/.local/bin:$PATH"

# Verify the installation
uv --version
```

### 5.3 Installationsergebnis

```text
uv 0.13.12 (x86_64-unknown-linux-gnu)
```

Die Installation wurde erfolgreich durchgeführt.

### 5.4 Wichtige uv-Befehle

| Befehl | Funktion |
|---|---|
| uv python install | Installation einer Python-Version |
| uv python list | Anzeige verfügbarer Python-Versionen |
| uv venv | Erstellung einer virtuellen Umgebung |
| uv pip install | Installation von Python-Paketen |
| uv sync | Synchronisierung der Projektabhängigkeiten |
| uv run | Ausführung eines Programms |
| uv add | Hinzufügen einer Projektabhängigkeit |
| uv lock | Festlegung reproduzierbarer Abhängigkeiten |

Offizielle Dokumentation:

https://docs.astral.sh/uv/

## 6. Installation von Python 3.12

Python 3.12 wird unabhängig von der vorhandenen
System-Python-Installation eingerichtet.

```bash
# Install Python 3.12
uv python install 3.12

# List installed Python versions
uv python list --only-installed

# Verify the system Python version
python3 --version

# Verify the project Python version
uv run --python 3.12 --no-project python --version
```

### 6.1 Installationsergebnis

```text
Installed Python 3.12.16
cpython-3.12.16-linux-x86_64-gnu
```

Python 3.12.16 wurde erfolgreich installiert.

Die vorhandene System-Python-Installation wird
durch die separate Installation nicht ersetzt.

### 6.2 Isolation der Entwicklungsumgebungen

Für unterschiedliche Forschungsrepositories werden
separate virtuelle Python-Umgebungen vorgesehen.

Dadurch werden Konflikte zwischen unterschiedlichen
Python-Versionen und Bibliotheksabhängigkeiten vermieden.

Die projektspezifischen Abhängigkeiten werden
in den nachfolgenden Modulen eingerichtet.

## 7. Modulare Projektstruktur

```bash
# External research software
mkdir -p external

# Technical documentation
mkdir -p docs/modules
mkdir -p docs/architecture
mkdir -p docs/research

# Software development
mkdir -p src experiments configs tests

# Experimental evaluation
mkdir -p results figures notebooks

# Automation
mkdir -p scripts
```

### 7.1 Vorgesehene Verzeichnisstruktur

```text
industrial-ai-scheduling/
├── external/
│   ├── jobshoplab/
│   └── unified-graph-rl-jssp/
├── docs/
│   ├── modules/
│   │   ├── Module_01_Development_Environment_DE.md
│   │   └── Module_02_Git_and_GitHub_DE.md
│   ├── architecture/
│   └── research/
├── src/
├── experiments/
├── configs/
├── tests/
├── results/
├── figures/
├── notebooks/
├── scripts/
├── README.md
├── REFERENCES.md
└── .gitignore
```

### 7.2 Verantwortlichkeiten der Verzeichnisse

| Verzeichnis | Beschreibung |
|---|---|
| external | Externe Forschungssoftware |
| docs/modules | Technische Entwicklungsdokumentation |
| docs/architecture | Softwarearchitekturen |
| docs/research | Forschungsfragen und Methoden |
| src | Eigene Softwareimplementierungen |
| experiments | Reproduzierbare Experimente |
| configs | Experimentkonfigurationen |
| tests | Automatisierte Softwaretests |
| results | Ausgewählte experimentelle Ergebnisse |
| figures | Wissenschaftliche Visualisierungen |
| notebooks | Explorative Datenanalyse |
| scripts | Automatisierung und Hilfsprogramme |

Die modulare Struktur unterstützt eine klare Trennung
zwischen Softwareentwicklung, Dokumentation und
experimenteller Evaluation.

## 8. Einbindung externer Forschungssoftware

### 8.1 JobShopLab

JobShopLab ist ein Python-basiertes Simulationsframework
für industrielle Produktionsablaufplanung und
Reinforcement Learning.

```bash
git clone \
https://github.com/proto-lab-ro/jobshoplab.git \
external/jobshoplab
```

Repository:

https://github.com/proto-lab-ro/jobshoplab

Technische Dokumentation:

https://proto-lab-ro.github.io/jobshoplab/

### 8.2 Unified Graph RL JSSP

Dieses Forschungsrepository untersucht graphbasierte
Produktionsablaufplanung mit Graph Neural Networks
und Reinforcement Learning.

```bash
git clone \
https://github.com/proto-lab-ro/unified-graph-rl-jssp.git \
external/unified-graph-rl-jssp
```

Repository:

https://github.com/proto-lab-ro/unified-graph-rl-jssp

### 8.3 Trennung externer und eigener Implementierungen

Externe Forschungsrepositories werden im Verzeichnis
`external/` verwaltet.

Sie behalten ihre ursprüngliche Versionshistorie und
werden nicht als eigene Software veröffentlicht.

Eigene Implementierungen und experimentelle Erweiterungen
werden getrennt dokumentiert.

Die jeweiligen Softwarelizenzen und Urheberrechte
sind zu beachten.

## 9. Reproduzierbarkeit

Für wissenschaftliche Experimente werden folgende
Informationen dokumentiert:

- Repository URL
- Git commit hash
- Python version
- Dependency versions
- Hardware configuration
- Experiment configuration
- Random seed
- Evaluation metrics
- Runtime information

Nach dem Klonen externer Forschungsrepositories können
die verwendeten Versionen überprüft werden.

```bash
git -C external/jobshoplab rev-parse HEAD

git -C external/unified-graph-rl-jssp rev-parse HEAD
```

## 10. Entwicklungsstatus

| Aufgabe | Status |
|---|---|
| Linux-Entwicklungsumgebung | Abgeschlossen |
| Projektverzeichnis | Erstellt |
| Installation von uv 0.13.12 | Abgeschlossen |
| Installation von Python 3.12.16 | Abgeschlossen |
| Modulare Verzeichnisstruktur | Abgeschlossen |
| Externe Forschungsrepositories | Abgeschlossen |
| Git- und GitHub-Integration | Siehe Module 02 |
| Projektspezifische Abhängigkeiten | Nachfolgendes Modul |
| Erste Produktionssimulation | Nachfolgendes Modul |

## 11. Ergebnis

Dieses Modul definiert die technische Grundlage für
die Entwicklung und Evaluation KI-basierter industrieller
Optimierungsverfahren.

Die separate Python-Installation und die modulare
Projektstruktur unterstützen eine nachvollziehbare,
portable und reproduzierbare Arbeitsweise.

## 12. Weiterführendes Modul

[Module 02 – Versionsverwaltung mit Git und GitHub](Module_02_Git_and_GitHub_DE.md)

Schwerpunkte:

- Lokale Git-Konfiguration
- Sichere SSH-Authentifizierung
- Git-Commit-Workflow
- GitHub-Integration
- Verwaltung externer Forschungssoftware
- Geräteübergreifende Projektentwicklung

## Referenzen

- https://docs.astral.sh/uv/
- https://www.python.org/
- https://github.com/proto-lab-ro/jobshoplab
- https://proto-lab-ro.github.io/jobshoplab/
- https://github.com/proto-lab-ro/unified-graph-rl-jssp
