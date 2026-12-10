# Fehlerinjektions-Experimente

## Rahmenbedingungen

- Simuliert werden ausschließlich **zufällige Hardware-Fehler**, keine gezielten Angriffe.
- Injizierte Werte liegen innerhalb der gewöhnlichen Wertebereiche der jeweiligen Schicht (`[min_val, max_val]`).

---

## 1. Gewichts-Bitflip-Injektion

> Bitpositionen bezogen auf float32: Bit 31 = Vorzeichen, Bits 30–23 = Exponent, Bits 22–0 = Mantisse.

### 1.1 Feste Position, variierendes Bit → Einfluss auf die Accuracy

| Variante                  | Bitbereich        |
|---------------------------|-------------------|
| Höheres Exponentenbit     | 2^27 – 2^30       |
| Niedrigeres Exponentenbit | 2^23 – 2^26       |
| Höheres Mantissenbit      | 2^12 – 2^22       |

### 1.2 Variierende Position

- Bitflip in Bit 2^30
- Bitflip in einem der höheren Exponentenbits (2^27 – 2^30)

### 1.3 Variierende Injektionsanzahl

- Bitflip in einem der höheren Exponentenbits (2^27 – 2^30)

---

## 2. Aktivierungsinjektion

Injizierter Wert: zufällig aus `[min_val, max_val]` der jeweiligen Schicht.

| Schicht       | Netz | Variierende Position | Variierende Injektionsanzahl |
|---------------|------|:--------------------:|:----------------------------:|
| Linear-Hidden | MLP  | ✓                    | ✓                            |
| conv1         | CNN  | ✓                    | ✓                            |
| conv2         | CNN  | ✓                    | ✓                            |
| pool          | CNN  | ✓                    | ✓                            |

---

## 3. Übersicht: Freiheitsgrade (für die Dokumentation)

|                                | **CNN**                                                                                                                                                                                                                                                                                                                                                                                  | **MLP**                                                                                                                                                                                                                                    | **Σ**  |
|--------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------:|
| **Gewichts-Bitflip-Injektion** | **(10)**<br>*conv1-Schicht:*<br>• Höheres Exponentenbit (feste Position)<br>• Niedrigeres Exponentenbit (feste Position)<br>• Mantissenbit (feste Position)<br>• Position (festes Bit)<br>• Injektionsanzahl<br>*Linear-Schicht:*<br>• Höheres Exponentenbit (feste Position)<br>• Niedrigeres Exponentenbit (feste Position)<br>• Mantissenbit (feste Position)<br>• Position (festes Bit)<br>• Injektionsanzahl | **(5)**<br>*Hidden-Schicht:*<br>• Höheres Exponentenbit (feste Position)<br>• Niedrigeres Exponentenbit (feste Position)<br>• Mantissenbit (feste Position)<br>• Position (festes Bit)<br>• Injektionsanzahl | **15** |
| **Aktivierungsinjektion**      | **(6)**<br>• Position in conv1<br>• Position in conv2<br>• Position in pool<br>• Injektionsanzahl in conv1<br>• Injektionsanzahl in conv2<br>• Injektionsanzahl in pool                                                                                                                                                                                                                  | **(2)**<br>• Position in Hidden<br>• Injektionsanzahl in Hidden                                                                                                                                                                             | **8**  |
| **Σ**                          | **16**                                                                                                                                                                                                                                                                                                                                                                                   | **7**                                                                                                                                                                                                                                      | **23** |