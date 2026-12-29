# Fehlerinjektion mit MNIST

Dieses Projekt entstand im Rahmen eines Projektseminars an der HTW Dresden. Es untersucht die Auswirkungen softwarebasierter Fehlerinjektion auf zwei neuronale Netzarchitekturen zur Klassifikation handgeschriebener Ziffern anhand des MNIST-Datensatzes:

- Convolutional Neural Network (CNN)
- Multilayer Perceptron (MLP)

Das Projekt unterstützt zwei Fehlerinjektionsmethoden: das Überschreiben von Aktivierungswerten während der Inferenz mithilfe von PyTorchFI und das Kippen einzelner Bits in Float32-Modellgewichten. In den Experimenten werden die Vorhersagen und Klassifikationsgenauigkeiten mit und ohne Fehlerinjektion verglichen.

## Voraussetzungen

- Python 3.10 (empfohlen; neuere Versionen müssen mit den verwendeten Abhängigkeiten kompatibel sein)
- Internetverbindung für die erstmalige Installation der Abhängigkeiten und das Herunterladen des MNIST-Datensatzes
- Optional: NVIDIA-Grafikkarte mit kompatiblem CUDA-Treiber

Das Modelltraining und die Experimente verwenden automatisch CUDA, sofern verfügbar, andernfalls die CPU.

## Installation

Repository klonen und in das Projektverzeichnis wechseln:

```bash
git clone https://github.com/naisonnn/mnist-fault-injection.git
cd mnist-fault-injection
```

Virtuelle Python-Umgebung erstellen:

```bash
python -m venv .venv
```

Unter Windows (PowerShell) aktivieren:

```powershell
.\.venv\Scripts\Activate.ps1
```

Alternativ unter Linux:

```bash
source .venv/bin/activate
```

PyTorch und die übrigen Projektabhängigkeiten installieren:

```bash
python src/config/setup_environment.py
python -m pip install -e .
```

Das Setup-Skript installiert PyTorch 2.9.1 und Torchvision 0.24.1. Wird über `nvidia-smi` eine NVIDIA-Grafikkarte erkannt, wird die CUDA-12.6-Variante installiert, andernfalls die CPU-Variante.

Die übrigen Abhängigkeiten sind in der `pyproject.toml` definiert. Auf anderen Plattformen müssen gegebenenfalls kompatible Versionen von PyTorch und Torchvision manuell installiert werden.

Alle nachfolgenden Befehle werden aus dem Projektverzeichnis bei aktivierter virtueller Umgebung ausgeführt.

## Verwendung

### 1. Referenzmodelle trainieren

```bash
python -m src.model.train --model cnn
python -m src.model.train --model mlp
```

Beide Modelle werden über fünf Epochen mit einer festen Aufteilung des Trainingsdatensatzes in 50.000 Trainingsbilder und 10.000 Validierungsbilder trainiert.

Der MNIST-Datensatz wird bei Bedarf automatisch heruntergeladen und im Verzeichnis `data/` gespeichert.

Die trainierten Modelle werden im Verzeichnis `checkpoints/` gespeichert:

| Modell | Checkpoint |
| --- | --- |
| CNN | `checkpoints/mnist_baseline.pt` |
| MLP | `checkpoints/mnist_mlp_baseline.pt` |

Bei erneutem Training wird der entsprechende Checkpoint überschrieben. Während eines laufenden oder noch fortzusetzenden Experimentdurchlaufs sollten die Modelle daher nicht erneut trainiert werden.

### 2. Experimentkonfigurationen generieren

```bash
python -m src.fault_injection.generate_experiments
```

Das Skript generiert die standardmäßige Experiment-Suite im Verzeichnis `experiments/final/`. Diese umfasst 96 JSON-Konfigurationen mit insgesamt 741 Einzelversuchen für beide Fehlerinjektionsmethoden.

Über `--output-dir` kann ein alternatives Ausgabeverzeichnis angegeben werden.

Vor der Durchführung der Experimente können sämtliche Konfigurationen und die benötigten Checkpoints validiert werden:

```bash
python -m src.fault_injection.run_suite --check-config
```

### 3. Experiment-Suite ausführen

#### Pilotlauf

Für einen verkürzten Testlauf kann die Anzahl der Testbilder pro Einzelversuch begrenzt werden:

```bash
python -m src.fault_injection.run_suite --limit 100
```

Die Ergebnisse werden im Verzeichnis `results/pilot/limit_100/` gespeichert.

Bei Experimenten mit zufälligen Aktivierungswerten erfolgt die Kalibrierung weiterhin anhand des vollständigen Validierungsdatensatzes.

#### Vollständiger Messlauf

Um die gesamte Experiment-Suite mit allen 10.000 MNIST-Testbildern auszuführen:

```bash
python -m src.fault_injection.run_suite
```

Die Ergebnisse werden standardmäßig im Verzeichnis `results/final/` gespeichert.

Für jede Experimentkonfiguration wird eine separate CSV-Datei erzeugt. Zusätzlich wird ein Laufmanifest erstellt, das unter anderem die Prüfsummen der Konfigurationen und Checkpoints sowie die Anzahl der verwendeten Testbilder erfasst.

Über folgende Parameter können alternative Verzeichnisse angegeben werden:

- `--config-dir`: Verzeichnis der Experimentkonfigurationen
- `--output-dir`: Ausgabeverzeichnis der Ergebnisse

#### Unterbrochenen Messlauf fortsetzen

```bash
python -m src.fault_injection.run_suite --resume
```

Bereits vollständig abgeschlossene Experimente werden dabei übersprungen.

Bei einem Pilotlauf oder einem Lauf mit benutzerdefinierten Verzeichnissen müssen dieselben Parameter wie beim ursprünglichen Start angegeben werden. Die Experimentkonfigurationen, Checkpoints und die Anzahl der Testbilder müssen unverändert bleiben.

### 4. Einzelne Experimente ausführen (optional)

Einzelne JSON-Konfigurationen können unabhängig von einer Experiment-Suite validiert und ausgeführt werden.

Beispiel für die Validierung einer zuvor generierten Konfiguration:

```bash
python -m src.fault_injection.run_experiments --config experiments/final/weight_bitflip/cnn/conv1/varying_position/bit_30.json --check-config
```

Ausführung des Experiments mit 100 Testbildern:

```bash
python -m src.fault_injection.run_experiments --config experiments/final/weight_bitflip/cnn/conv1/varying_position/bit_30.json --limit 100 --output results/single/bit_30.csv
```

Wird `--limit` weggelassen, erfolgt die Auswertung anhand des vollständigen in der Konfiguration angegebenen Datensatzes.

#### Eigene Experimentkonfigurationen

Eigene Experimente können über JSON-Dateien definiert werden.

Beispiel für eine Aktivierungsinjektion im MLP (`experiments/custom.json`):

```json
{
    "model": "mlp",
    "checkpoint": "checkpoints/mnist_mlp_baseline.pt",
    "dataset": "test",
    "injection": {
        "method": "activation_overwrite",
        "layer": "hidden",
        "value": 100.0,
        "positions": [{"neuron": 0}]
    }
}
```

Diese Konfiguration kann über folgenden Befehl ausgeführt werden:

```bash
python -m src.fault_injection.run_experiments --config experiments/custom.json --output results/single/custom.csv
```

Die Experimentkonfigurationen unterstützen unter anderem:

- Modelle: `cnn` und `mlp`
- Datensätze: `test` und `validation` (bei letzterem ist `split_seed` erforderlich)
- Injektionsmethoden: `activation_overwrite` und `weight_bitflip`
- Einzelne Injektionspositionen (`positions`)
- Gruppen gleichzeitig injizierter Positionen (`position_groups`)
- Reproduzierbar zufällig ausgewählte Positionen (`random_positions`)
- Feste oder reproduzierbar zufällig bestimmte Aktivierungswerte und Bitpositionen

Weitere Beispiele finden sich in den automatisch generierten Experimentkonfigurationen.

### 5. Ergebnisse auswerten

Nach Abschluss der vollständigen Experiment-Suite können die Ergebnisse zusammengeführt, statistisch ausgewertet und visualisiert werden.

```bash
python -m src.analysis.collect_results
python -m src.analysis.statistics
python -m src.analysis.plot_results
```

Die Auswertung erfolgt in drei Schritten:

1. Zusammenführung der einzelnen Ergebnisdateien in einer gemeinsamen CSV-Datei.
2. Berechnung deskriptiver Statistiken.
3. Erstellung von Diagrammen.

Die Ergebnisse der Auswertung werden standardmäßig im Verzeichnis `results/analysis/final/` gespeichert:

| Ausgabe | Speicherort |
| --- | --- |
| Zusammengeführte Versuchsdaten | `combined.csv` |
| Statistische Auswertungen | `statistics/` |
| Diagramme (PNG und PDF) | `figures/` |

#### Auswertung eines Pilotlaufs

```bash
python -m src.analysis.collect_results --results-dir results/pilot/limit_100
python -m src.analysis.statistics --input results/analysis/pilot_limit_100/combined.csv
python -m src.analysis.plot_results --input results/analysis/pilot_limit_100/combined.csv
```

Wurde die Experiment-Suite in einem benutzerdefinierten Ausgabeverzeichnis gespeichert, muss dieses bei `collect_results` über `--results-dir` angegeben werden.

Wurde ein alternatives Konfigurationsverzeichnis verwendet, muss dieses entsprechend über `--config-dir` angegeben werden.

Die zusammengeführte CSV-Datei muss außerhalb des ursprünglichen Ergebnisverzeichnisses gespeichert werden.

### Weitere Hinweise

Bereits vorhandene Experiment- und Auswertungsdateien sind gegen versehentliches Überschreiben geschützt. Für erneute Durchläufe können alternative Ausgabeverzeichnisse beziehungsweise Dateipfade angegeben werden.

Eine Übersicht der verfügbaren Kommandozeilenparameter erhält man über `--help`, beispielsweise:

```bash
python -m src.fault_injection.run_suite --help
```

## Projektstruktur

```text
src/
├── analysis/          # Zusammenführung, Statistik und Visualisierung
├── config/            # Einrichtung der Python-Umgebung
├── data/              # Laden des MNIST-Datensatzes
├── fault_injection/   # Injektionsmethoden und Experimentdurchführung
├── model/             # CNN, MLP und Modelltraining
└── presentation/      # Präsentationsmaterialien und Manim-Animationen
tests/                 # Automatisierte Unit- und Integrationstests
docs/                  # Projektdokumentation und Quellen
pyproject.toml         # Projektmetadaten und Abhängigkeiten
```

Die Verzeichnisse `data/`, `checkpoints/`, `experiments/final/` und `results/` werden lokal erzeugt und sind von der Versionsverwaltung ausgeschlossen.

## Tests

Die automatisierten Tests können aus dem Projektverzeichnis mit folgendem Befehl ausgeführt werden:

```bash
python -m unittest discover -s tests -v
```