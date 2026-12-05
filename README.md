# medtech-python-tools

Python-Werkzeuge aus der Medizintechnik: CT-/MRT-Bilder (DICOM) auslesen, EKG-Signale analysieren und Herzschläge mit maschinellem Lernen klassifizieren.

Entstanden als eigenes Lernprojekt neben dem Studium der Biomedizintechnik (FH Dortmund).

## Inhalt

| Datei | Funktion |
|---|---|
| `dicom_info.py` | Liest DICOM-Dateien (CT/MRT), gibt Metadaten aus, rechnet CT-Werte in Hounsfield-Einheiten um, zeigt das Bild mit Fensterung (Window/Level) und ein Histogramm |
| `ekg_analyse.py` | Filtert ein EKG (Butterworth-Bandpass 5–15 Hz), erkennt R-Zacken, berechnet Herzfrequenz und HRV (SDNN, RMSSD) |
| `ki_schlagklassifikation.py` | Erkennt ventrikuläre Extrasystolen (PVC) mit einem Random Forest (scikit-learn), inter-patient evaluiert |

## KI: Normalschlag oder ventrikuläre Extrasystole?

**Daten:** MIT-BIH Arrhythmia Database (PhysioNet), 44 Aufnahmen, Annotationen von Kardiologen. Aufnahmen mit Herzschrittmacher sind ausgeschlossen.

**Merkmale pro Herzschlag (29):**
- Rhythmus: RR-Intervall davor und danach, Verhältnis zum lokalen Mittel der letzten 10 Schläge
- Form: QRS-Komplex von −90 bis +160 ms um die R-Zacke, Bandpass 0,5–40 Hz, pro Patient amplitudennormiert, auf 25 Werte abgetastet

**Evaluierung:** inter-patient nach de Chazal et al. (2004). Trainiert auf 22 Patienten (DS1), getestet auf 22 anderen Patienten (DS2), die das Modell nie gesehen hat.

**Ergebnis auf den Testpatienten (47.246 Schläge):**

| Klasse | Sensitivität | Pos. Vorhersagewert |
|---|---|---|
| PVC (V) | 97,6 % | 91,1 % |
| Normal (N) | 99,3 % | 99,8 % |

![KI-Ergebnis](bilder/ki_ergebnis.png)

Die wichtigsten Merkmale sind die Rhythmus-Merkmale: Eine PVC kommt zu früh, danach folgt eine kompensatorische Pause.

**Grenzen:** Nur zwei Klassen (N/V). Supraventrikuläre Schläge (S) und Fusionsschläge (F) sind nicht berücksichtigt. Die Schlagpositionen stammen aus den Annotationen und nicht aus der eigenen R-Zacken-Erkennung.

## EKG-Analyse

![EKG Record 105](bilder/ekg_record_105.png)

## DICOM

![CT mit Fensterung](bilder/dicom_ct.png)

## Installation

Mit Anaconda (Anaconda Prompt):

```
conda create -n medtech python=3.12 -y
conda activate medtech
pip install -r requirements.txt
```

## Beispiele

```
python dicom_info.py
python dicom_info.py --beispiel mr --fenster knochen
python ekg_analyse.py --record 100 --sekunden 20
python ki_schlagklassifikation.py --schnell   # 12 Aufnahmen, schneller Test
python ki_schlagklassifikation.py             # volle Auswertung DS1/DS2
```

## Datenquellen und Literatur

- Moody GB, Mark RG: The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol 20(3):45–50, 2001. [PhysioNet](https://physionet.org/content/mitdb/)
- de Chazal P, O'Dwyer M, Reilly RB: Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Trans Biomed Eng 51(7):1196–1206, 2004.
- DICOM-Beispieldateien aus `pydicom` (`CT_small.dcm`, `MR_small.dcm`)

## Hinweis

Lernprojekt, kein Medizinprodukt. Nicht für Diagnosen verwenden.
