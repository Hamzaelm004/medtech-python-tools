"""
ki_schlagklassifikation.py - Maschinelles Lernen: Normalschlaege vs. ventrikulaere
Extrasystolen (PVC) im EKG erkennen.

Was das Programm macht:
  1. Laedt EKG-Aufnahmen und die Schlag-Annotationen der Kardiologen aus der
     MIT-BIH Arrhythmia Database (PhysioNet). Beim ersten Start werden die Daten
     in den Ordner daten/mitdb heruntergeladen (ca. 100 MB), danach lokal gelesen.
  2. Schneidet um jeden Herzschlag ein kurzes Fenster aus und berechnet Merkmale:
       - Rhythmus: RR-Intervall davor und danach, Verhaeltnis zum lokalen Mittel
         (eine PVC kommt zu frueh, danach folgt eine kompensatorische Pause)
       - Form: der QRS-Komplex als 25 Abtastwerte (PVCs sind breit und anders geformt)
  3. Trainiert einen Random Forest (scikit-learn) auf einer Gruppe von Patienten
     und testet auf ANDEREN Patienten (inter-patient, Aufteilung DS1/DS2 nach
     de Chazal et al. 2004). So sieht man, ob das Modell auf neue Patienten
     uebertragbar ist und nicht nur Patienten wiedererkennt.
  4. Gibt Sensitivitaet, positiven Vorhersagewert und Konfusionsmatrix aus und
     speichert eine Abbildung (ki_ergebnis.png).

Aufruf:
  python ki_schlagklassifikation.py            # alle 44 Aufnahmen (DS1/DS2)
  python ki_schlagklassifikation.py --schnell  # nur 12 Aufnahmen, zum Ausprobieren

Hinweis: Lernprojekt, kein Medizinprodukt. Die Schlagpositionen stammen aus den
Annotationen; in der Praxis muesste man die R-Zacken zuerst selbst erkennen
(siehe ekg_analyse.py).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, resample
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

DATENORDNER = Path("daten/mitdb")
FS = 360

# Inter-patient-Aufteilung nach de Chazal et al. (2004).
# Die Aufnahmen mit Herzschrittmacher (102, 104, 107, 217) sind ausgeschlossen.
DS1_TRAINING = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
                "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
                "223", "230"]
DS2_TEST = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
            "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
            "233", "234"]

# Kleinere Auswahl fuer einen schnellen Test (jede Gruppe enthaelt PVCs)
SCHNELL_TRAINING = ["106", "119", "208", "203", "116", "101"]
SCHNELL_TEST = ["100", "105", "200", "213", "221", "233"]

# Annotationssymbole nach AAMI: N = normal (inkl. Schenkelblock), V = ventrikulaer
SYMBOLE_N = {"N", "L", "R", "e", "j"}
SYMBOLE_V = {"V", "E"}

# Fenster um die R-Zacke fuer die Formmerkmale (in Sekunden)
FENSTER_VOR = 0.09
FENSTER_NACH = 0.16
FORM_PUNKTE = 25


def daten_laden(records):
    """Laedt fehlende Aufnahmen von PhysioNet herunter (nur beim ersten Mal)."""
    fehlend = [r for r in records if not (DATENORDNER / f"{r}.dat").exists()]
    if fehlend:
        print(f"Lade {len(fehlend)} Aufnahmen von PhysioNet herunter ...")
        DATENORDNER.mkdir(parents=True, exist_ok=True)
        wfdb.download_records("mitdb", DATENORDNER, records=fehlend, annotators=["atr"])


def bandpass(signal, fs, f_unten=0.5, f_oben=40.0, ordnung=2):
    """Entfernt Grundlinienschwankung (< 0,5 Hz) und hochfrequentes Rauschen (> 40 Hz).
    Breiter als in ekg_analyse.py, weil hier die Form des QRS-Komplexes erhalten bleiben soll."""
    nyq = fs / 2
    b, a = butter(ordnung, [f_unten / nyq, f_oben / nyq], btype="band")
    return filtfilt(b, a, signal)


def merkmale_einer_aufnahme(record):
    """Berechnet fuer jeden N- oder V-Schlag einer Aufnahme den Merkmalsvektor."""
    rec = wfdb.read_record(DATENORDNER / record, channels=[0], layout="uniform")
    ann = wfdb.read_annotations(DATENORDNER / record, annotator="atr")
    signal = bandpass(rec.p_signal[:, 0], FS)

    # Nur echte Herzschlaege behalten (keine Rhythmus- oder Rauschmarker)
    alle_schlaege = [(s, sym) for s, sym in zip(ann.sample, ann.symbol)
                     if sym in SYMBOLE_N | SYMBOLE_V | {"A", "a", "J", "S", "F", "/", "f", "Q"}]
    positionen = np.array([s for s, _ in alle_schlaege])
    symbole = [sym for _, sym in alle_schlaege]
    rr = np.diff(positionen) / FS  # RR-Intervalle in Sekunden

    # Amplituden-Normierung pro Patient: Median der R-Amplituden
    skala = np.median(np.abs(signal[positionen])) + 1e-6

    vor = int(FENSTER_VOR * FS)
    nach = int(FENSTER_NACH * FS)
    X, y = [], []
    for i in range(10, len(positionen) - 1):  # erste 10 Schlaege fuer das lokale Mittel
        sym = symbole[i]
        if sym not in SYMBOLE_N | SYMBOLE_V:
            continue
        p = positionen[i]
        if p - vor < 0 or p + nach > len(signal):
            continue

        rr_vor = rr[i - 1]
        rr_nach = rr[i]
        rr_lokal = np.mean(rr[i - 10:i])
        rhythmus = [rr_vor, rr_nach, rr_vor / rr_lokal, rr_nach / rr_vor]

        fenster = signal[p - vor:p + nach]
        fenster = (fenster - np.median(fenster)) / skala
        form = resample(fenster, FORM_PUNKTE)

        X.append(np.concatenate([rhythmus, form]))
        y.append(1 if sym in SYMBOLE_V else 0)
    return np.array(X), np.array(y)


def datensatz(records):
    """Fuegt die Merkmale mehrerer Aufnahmen zu einem Datensatz zusammen."""
    X_alle, y_alle = [], []
    for r in records:
        X, y = merkmale_einer_aufnahme(r)
        print(f"  Aufnahme {r}: {len(y):5d} Schlaege, davon {y.sum():4d} PVC")
        X_alle.append(X)
        y_alle.append(y)
    return np.vstack(X_alle), np.concatenate(y_alle)


def merkmalsnamen():
    namen = ["RR davor", "RR danach", "RR davor / lokal", "RR danach / davor"]
    zeiten = np.linspace(-FENSTER_VOR, FENSTER_NACH, FORM_PUNKTE) * 1000
    return namen + [f"Form {t:+.0f} ms" for t in zeiten]


def main():
    parser = argparse.ArgumentParser(description="KI: Normalschlag vs. PVC (Random Forest)")
    parser.add_argument("--schnell", action="store_true", help="nur 12 Aufnahmen verwenden")
    parser.add_argument("--speichern", default="ki_ergebnis.png", help="Dateiname der Abbildung")
    args = parser.parse_args()

    training = SCHNELL_TRAINING if args.schnell else DS1_TRAINING
    test = SCHNELL_TEST if args.schnell else DS2_TEST
    daten_laden(training + test)

    print("\nTrainingsdaten (Patientengruppe 1):")
    X_train, y_train = datensatz(training)
    print("\nTestdaten (Patientengruppe 2, vom Modell nie gesehen):")
    X_test, y_test = datensatz(test)

    # class_weight="balanced": PVCs sind selten, sie sollen trotzdem gleich viel zaehlen
    modell = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                    min_samples_leaf=5, n_jobs=-1, random_state=0)
    modell.fit(X_train, y_train)
    vorhersage = modell.predict(X_test)

    cm = confusion_matrix(y_test, vorhersage)
    tn, fp, fn, tp = cm.ravel()
    print("\n--- Ergebnis auf den Testpatienten ---")
    print(classification_report(y_test, vorhersage, target_names=["Normal (N)", "PVC (V)"],
                                digits=3))
    print(f"Sensitivitaet PVC (Se): {tp / (tp + fn) * 100:.1f} %  "
          f"(Anteil der echten PVCs, die erkannt wurden)")
    print(f"Pos. Vorhersagewert PVC (+P): {tp / (tp + fp) * 100:.1f} %  "
          f"(Anteil der als PVC erkannten Schlaege, die wirklich PVCs sind)")

    # Abbildung: Konfusionsmatrix, mittlere Schlagform, wichtigste Merkmale
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))

    ax1.imshow(cm, cmap="Blues")
    for (i, j), wert in np.ndenumerate(cm):
        ax1.text(j, i, f"{wert}", ha="center", va="center",
                 color="white" if wert > cm.max() / 2 else "black", fontsize=12)
    ax1.set_xticks([0, 1], ["Normal", "PVC"])
    ax1.set_yticks([0, 1], ["Normal", "PVC"])
    ax1.set_xlabel("Vorhersage")
    ax1.set_ylabel("Annotation (Kardiologe)")
    ax1.set_title("Konfusionsmatrix (Testpatienten)")

    t = np.linspace(-FENSTER_VOR, FENSTER_NACH, FORM_PUNKTE) * 1000
    form_test = X_test[:, 4:]
    ax2.plot(t, form_test[y_test == 0].mean(axis=0), label="Normal (Mittel)")
    ax2.plot(t, form_test[y_test == 1].mean(axis=0), label="PVC (Mittel)")
    ax2.axvline(0, color="gray", lw=0.5)
    ax2.set_xlabel("Zeit relativ zur R-Zacke (ms)")
    ax2.set_ylabel("normierte Amplitude")
    ax2.set_title("Mittlere Schlagform")
    ax2.legend()

    wichtig = np.argsort(modell.feature_importances_)[-10:]
    ax3.barh(np.array(merkmalsnamen())[wichtig], modell.feature_importances_[wichtig],
             color="steelblue")
    ax3.set_title("Die 10 wichtigsten Merkmale")
    ax3.set_xlabel("Wichtigkeit (Random Forest)")

    fig.tight_layout()
    fig.savefig(args.speichern, dpi=120)
    print(f"\nAbbildung gespeichert: {args.speichern}")


if __name__ == "__main__":
    main()
