# Module 02 – Versionsverwaltung mit Git und GitHub

## Industrial AI Scheduling

**Themenbereich:** Versionsverwaltung, Softwareentwicklung
und reproduzierbare Forschungsprozesse

## 1. Zielsetzung

Ziel dieses Moduls ist die Einrichtung einer
nachvollziehbaren und geräteunabhängigen
Versionsverwaltung für wissenschaftliche
Softwareentwicklung.

Die Versionsverwaltung unterstützt:

- Nachvollziehbare Softwareentwicklung
- Dokumentation technischer Änderungen
- Verwaltung experimenteller Konfigurationen
- Reproduzierbarkeit wissenschaftlicher Ergebnisse
- Sichere Authentifizierung
- Geräteübergreifende Zusammenarbeit
- Veröffentlichung eigener Forschungsimplementierungen
- Trennung externer und eigener Software

## 2. Git und GitHub

Git ist ein verteiltes Versionsverwaltungssystem.

GitHub stellt eine Plattform zur Verwaltung und
Veröffentlichung von Git-Repositories bereit.

| Komponente | Funktion |
|---|---|
| Working Directory | Aktuelle Projektdateien |
| Staging Area | Vorbereitung ausgewählter Änderungen |
| Local Repository | Lokale Versionshistorie |
| Remote Repository | Zentrale Projektverwaltung |
| SSH | Sichere Authentifizierung |

### 2.1 Entwicklungsworkflow

```text
Working Directory
        |
        | git add
        v
Staging Area
        |
        | git commit
        v
Local Repository
        |
        | git push
        v
Remote Repository (GitHub)
```

## 3. Initialisierung des Git-Repositories

```bash
# Enter the project directory
cd ~/projects/industrial-ai-scheduling

# Initialize the repository
git init -b main

# Inspect the repository status
git status
```

Das Projekt verwendet einen eigenen Git-Versionsverlauf.

Externe Forschungsrepositories werden separat verwaltet.

## 4. Konfiguration der Git-Identität

Git speichert den Namen und die E-Mail-Adresse
des Autors in jedem Commit.

Für öffentliche Repositories kann eine von GitHub
bereitgestellte noreply-Adresse verwendet werden.

```bash
# Configure the local Git identity
git config --local user.name "YOUR_GITHUB_USERNAME"

git config --local user.email "YOUR_GITHUB_NOREPLY_EMAIL"
```

Die noreply-Adresse ist in den GitHub-Einstellungen
unter Emails verfügbar.

https://github.com/settings/emails

### 4.1 Überprüfung der Konfiguration

```bash
git config --local user.name

git config --local user.email

git config --show-origin --get user.email
```

### 4.2 Konfigurationsebenen

| Option | Gültigkeitsbereich |
|---|---|
| --local | Aktuelles Git-Repository |
| --global | Alle Repositories des aktuellen Benutzers |
| --system | Systemweite Konfiguration |

Für dieses Projekt wird eine lokale Konfiguration
verwendet.

Dadurch bleiben andere Entwicklungsprojekte unabhängig.

## 5. Sichere Authentifizierung mit SSH

SSH ermöglicht eine sichere Authentifizierung
gegenüber GitHub.

Jedes Entwicklungsgerät kann ein eigenes
SSH-Schlüsselpaar verwenden.

### 5.1 Erstellung eines SSH-Schlüsselpaars

```bash
# Create the SSH directory
mkdir -p ~/.ssh

chmod 700 ~/.ssh

# Generate a dedicated SSH key
ssh-keygen -t ed25519 \
    -C "github-portfolio" \
    -f ~/.ssh/id_ed25519_portfolio
```

Bei bereits vorhandenen Schlüsseln ist eine
versehentliche Überschreibung zu vermeiden.

### 5.2 Öffentlicher und privater Schlüssel

| Datei | Funktion |
|---|---|
| id_ed25519_portfolio | Privater Schlüssel |
| id_ed25519_portfolio.pub | Öffentlicher Schlüssel |

Der private Schlüssel darf nicht veröffentlicht
oder in Git-Repositories gespeichert werden.

Der öffentliche Schlüssel wird bei GitHub registriert.

```bash
# Display the public key
cat ~/.ssh/id_ed25519_portfolio.pub
```

GitHub SSH-Einstellungen:

https://github.com/settings/keys

### 5.3 Konfiguration eines SSH-Host-Alias

Die Datei `~/.ssh/config` ermöglicht die
Verwendung separater SSH-Identitäten.

Beispielkonfiguration:

```text
Host github-portfolio
    HostName github.com
    User git
    IdentityFile ~/.ssh/id_ed25519_portfolio
    IdentitiesOnly yes
```

Der Dateiname muss dem tatsächlich verwendeten
privaten Schlüssel entsprechen.

```bash
chmod 600 ~/.ssh/config
```

### 5.4 Überprüfung der SSH-Verbindung

```bash
ssh -T git@github-portfolio
```

Bei der ersten Verbindung muss der Fingerabdruck
des GitHub-Servers überprüft werden.

Offizielle Referenz:

https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints

Erwartete Ausgabe nach erfolgreicher Authentifizierung:

```text
Hi YOUR_GITHUB_USERNAME!
You've successfully authenticated,
but GitHub does not provide shell access.
```

Die erfolgreiche SSH-Authentifizierung wurde
in der Referenzumgebung verifiziert.

## 6. Verwaltung externer Forschungssoftware

Externe Forschungsrepositories werden unter
`external/` gespeichert.

```text
industrial-ai-scheduling/
├── external/
│   ├── jobshoplab/
│   └── unified-graph-rl-jssp/
├── src/
├── experiments/
├── tests/
├── docs/
└── README.md
```

Externe Repositories behalten ihre eigene
Versionshistorie.

Eigene Implementierungen werden unabhängig
entwickelt und dokumentiert.

## 7. Ausschluss nicht relevanter Dateien

Die Datei `.gitignore` definiert Dateien und
Verzeichnisse, die nicht in die Versionsverwaltung
aufgenommen werden sollen.

Beispiele:

```gitignore
/external/

.venv/
__pycache__/
*.pyc

.pytest_cache/

.env
.env.*
!.env.example

*.pem
*.key

*.pt
*.pth
*.ckpt

*.duckdb
*.duckdb.wal

/results/raw/
```

### 7.1 Überprüfung der Ausschlussregeln

```bash
git check-ignore -v external/jobshoplab

git check-ignore -v external/unified-graph-rl-jssp

git status
```

Bereits von Git erfasste Dateien werden durch
.gitignore nicht automatisch aus der
Versionsverwaltung entfernt.

## 8. Erstellung eines Commits

```bash
# Inspect modified files
git status

# Stage selected project files
git add README.md REFERENCES.md .gitignore docs/

# Review staged changes
git diff --cached --stat

git diff --cached

# Create a commit
git commit -m "docs: initialize industrial AI scheduling project"
```

### 8.1 Überprüfung der Versionshistorie

```bash
git log --oneline

git log -1 --format=fuller

git status
```

## 9. Einrichtung des GitHub-Repositories

Projektname:

```text
industrial-ai-scheduling
```

Das Remote-Repository dient der Veröffentlichung
eigener Forschungssoftware und technischer
Dokumentation.

Bei der Erstellung eines neuen Remote-Repositories
wird auf eine zusätzliche Initialisierung mit
README und .gitignore verzichtet, sofern diese
Dateien bereits lokal vorhanden sind.

### 9.1 Verbindung mit dem Remote-Repository

```bash
git remote add origin \
    git@github-portfolio:portfoliodigital/industrial-ai-scheduling.git
```

### 9.2 Überprüfung der Remote-Konfiguration

```bash
git remote -v
```

### 9.3 Änderung einer bestehenden Remote-Adresse

```bash
git remote set-url origin \
    git@github-portfolio:portfoliodigital/industrial-ai-scheduling.git
```

### 9.4 Erster Push

```bash
git push -u origin main
```

Die Option `-u` verbindet den lokalen Branch
mit dem entsprechenden Remote-Branch.

Nachfolgende Änderungen können mit `git push`
übertragen werden.

## 10. Standardworkflow für die Softwareentwicklung

### 10.1 Beginn einer Entwicklungsphase

```bash
git status

git pull --ff-only
```

### 10.2 Abschluss einer Entwicklungsphase

```bash
git status

git add docs/ src/ experiments/ tests/ configs/

git diff --cached --stat

git commit -m "feat: add scheduling experiment"

git push
```

Vor jedem Commit werden die ausgewählten Änderungen
überprüft.

## 11. Konventionen für Commit-Nachrichten

| Prefix | Bedeutung |
|---|---|
| docs | Technische Dokumentation |
| feat | Neue Funktionalität |
| fix | Fehlerkorrektur |
| test | Softwaretests |
| refactor | Softwareumstrukturierung |
| experiment | Experimentelle Untersuchungen |
| results | Experimentelle Ergebnisse |
| chore | Entwicklungsinfrastruktur |

Beispiele:

```text
docs: document simulation architecture
feat: implement scheduling benchmark
test: add environment validation tests
fix: correct scheduling constraints
experiment: evaluate solver generalization
results: add benchmark visualizations
```

Commit-Nachrichten werden in englischer Sprache
verfasst.

## 12. Reproduzierbarkeit externer Software

Die verwendeten Versionen externer
Forschungsrepositories werden anhand ihrer
Git-Commit-IDs dokumentiert.

```bash
git -C external/jobshoplab rev-parse HEAD

git -C external/unified-graph-rl-jssp rev-parse HEAD
```

Für spätere Experimente werden zusätzlich
Python-Versionen, Abhängigkeiten, Konfigurationen
und Zufallsseeds dokumentiert.

## 13. Geräteübergreifende Projektverwaltung

Das Remote-Repository ermöglicht die Fortsetzung
der Entwicklung auf unterschiedlichen Computern.

Auf einem neuen Entwicklungsgerät werden Git,
Python und die erforderlichen Entwicklungswerkzeuge
eingerichtet.

Anschließend wird ein neuer SSH-Schlüssel registriert.

### 13.1 Wiederherstellung des Projekts

```bash
mkdir -p ~/projects

cd ~/projects

git clone \
    git@github-portfolio:portfoliodigital/industrial-ai-scheduling.git

cd industrial-ai-scheduling
```

Der SSH-Alias muss auf dem neuen Gerät
zuvor eingerichtet werden.

### 13.2 Wiederherstellung der Entwicklungsumgebung

Folgende Komponenten müssen bei Bedarf separat
wiederhergestellt werden:

- Python-Umgebung
- Projektabhängigkeiten
- Externe Forschungsrepositories
- Modellartefakte
- Nicht veröffentlichte experimentelle Daten
- Lokale Konfigurationsdateien

Nicht übertragene lokale Änderungen sind nicht
automatisch im Remote-Repository verfügbar.

### 13.3 Geplante Automatisierung

Für eine reproduzierbare Einrichtung sind folgende
Projektdateien vorgesehen:

```text
.python-version
pyproject.toml
uv.lock

scripts/
    setup_environment.sh
    clone_external_repositories.sh
    verify_environment.sh
```

Diese Dateien werden im weiteren Projektverlauf
entsprechend den tatsächlichen Anforderungen erstellt.

## 14. Sicherheitsgrundsätze

- Keine Veröffentlichung privater SSH-Schlüssel
- Keine Speicherung von Zugangsdaten im Repository
- Verwendung einer GitHub-noreply-Adresse
- Überprüfung von Änderungen vor jedem Push
- Separate Verwaltung externer Forschungssoftware
- Beachtung von Urheberrechten und Softwarelizenzen

## 15. Entwicklungsstatus

- [x] SSH-Schlüsselpaar erstellt
- [x] Öffentlichen Schlüssel bei GitHub registriert
- [x] SSH-Authentifizierung erfolgreich verifiziert
- [ ] Lokale Git-Konfiguration abschließend überprüft
- [ ] Projektdateien vollständig erfasst
- [ ] Initialen Commit erstellt
- [ ] Remote-Repository eingerichtet
- [ ] Ersten Push erfolgreich durchgeführt

## 16. Ergebnis

Dieses Modul beschreibt die Grundlage einer
professionellen, sicheren und geräteunabhängigen
Versionsverwaltung.

Eigene Softwareimplementierungen, technische
Dokumentationen und experimentelle Ergebnisse
können schrittweise und nachvollziehbar
weiterentwickelt werden.

## 17. Weiterführendes Modul

**Module 03 – JobShopLab: Softwarearchitektur
und industrielle Produktionssimulation**

Schwerpunkte:

- Analyse der Repository-Struktur
- Installation der Projektabhängigkeiten
- Virtuelle Python-Umgebungen
- Diskrete Produktionssimulation
- State Machine
- Observation Space
- Action Space
- Reward-Funktionen
- Erste Simulationsexperimente

## Referenzen

- https://git-scm.com/doc
- https://docs.github.com/
- https://github.com/settings/emails
- https://github.com/settings/keys
- https://docs.astral.sh/uv/
