# Aktivierungsversuche

`conv1_positions.json` enthält dieselben fünf CNN-Positionen wie der bisherige Runner. Jede Listenposition ergibt einen eigenen Versuch und eine CSV-Zeile. Pro Bild wird ein Aktivierungswert überschrieben; der Batch-Index `0` und die Batchgröße `1` sind fest.

Aus dem Projektverzeichnis in PowerShell:

```powershell
# Konfiguration, Checkpoint und Positionen prüfen, ohne MNIST zu laden oder eine CSV zu schreiben.
.\.venv\Scripts\python.exe -m src.fault_injection.run_experiments --config experiments\conv1_positions.json --check-config

# Optionaler Probelauf mit 100 Bildern; ohne --limit wird der gesamte Satz ausgewertet.
.\.venv\Scripts\python.exe -m src.fault_injection.run_experiments --config experiments\conv1_positions.json --limit 100 --output results\conv1_check.csv

# Konfigurations- und Injektionstests mit künstlichen Bildern, ohne MNIST.
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Relative Checkpoint-Pfade beziehen sich auf das Projektverzeichnis. Für `dataset: "validation"` ist `split_seed` Pflicht, bei `dataset: "test"` entfällt es. `activation_overwrite` erwartet bei einer Faltung `channel`, `row` und `column`, bei einer linearen Schicht nur `neuron` (jeweils ab Index 0). Erlaubte Schichtnamen kommen aus dem tatsächlichen Modell.

Der Modus `--check-config` lädt den Checkpoint und prüft die Ausgabeform der gewählten Schicht mit einem künstlichen Bild. Er prüft sämtliche Listeneinträge und lässt die Messung aus.

`verified_injections` zählt nachgewiesene Änderungen am Ziel. Wenn der Zielwert dort bereits vorhanden war und sonst nichts verändert wurde, zählt das separat unter `unchanged_targets`.
