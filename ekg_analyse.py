"""
ekg_analyse.py - EKG filtern, R-Zacken erkennen und Herzfrequenz berechnen.

Was das Programm macht:
  1. Laedt ein echtes EKG aus der MIT-BIH Arrhythmia Database (PhysioNet)
     oder erzeugt ein kuenstliches Test-EKG (ohne Internet).
  2. Filtert das Signal mit einem Bandpass (5-15 Hz), damit der QRS-Komplex
     hervorsticht und Grundlinienschwankung und Rauschen verschwinden.
  3. Erkennt die R-Zacken mit scipy.signal.find_peaks.
  4. Berechnet RR-Intervalle, die Herzfrequenz in Schlaegen pro Minute und
     zwei Standardwerte der Herzratenvariabilitaet (HRV): SDNN und RMSSD.

Aufruf:
  python ekg_analyse.py                 # Test-EKG (offline)
  python ekg_analyse.py --record 100    # echtes EKG, Record 100 aus MIT-BIH
  python ekg_analyse.py --record 105 --sekunden 20
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def lade_mitbih(record, sekunden):
    """Laedt einen MIT-BIH-Record direkt von PhysioNet (Internet noetig)."""
    import wfdb  # erst hier importieren, damit der Test-Modus ohne wfdb laeuft

    fs = 360  # MIT-BIH ist mit 360 Hz abgetastet
    try:
        rec = wfdb.read_record(f"physionet://mitdb/latest/{record}",
                               stop=int(sekunden * fs), channels=[0], layout="uniform")
    except (AttributeError, TypeError):
        # aeltere wfdb-Versionen (< 5) kennen read_record noch nicht
        rec = wfdb.rdrecord(str(record), pn_dir="mitdb", sampto=int(sekunden * fs),
                            channels=[0])
    signal = rec.p_signal[:, 0]  # Kanal 0 (meist MLII)
    return signal, rec.fs


def test_ekg(sekunden, fs=360, puls=72):
    """Erzeugt ein einfaches kuenstliches EKG mit Rauschen und Grundlinienschwankung."""
    t = np.arange(0, sekunden, 1 / fs)
    signal = np.zeros_like(t)
    rr = 60 / puls
    rng = np.random.default_rng(0)
    schlag = 0.5
    while schlag < sekunden:
        # P-Welle, QRS-Komplex und T-Welle als Gauss-Kurven
        signal += 0.15 * np.exp(-((t - (schlag - 0.16)) ** 2) / (2 * 0.02 ** 2))
        signal += -0.1 * np.exp(-((t - (schlag - 0.025)) ** 2) / (2 * 0.008 ** 2))
        signal += 1.0 * np.exp(-((t - schlag) ** 2) / (2 * 0.01 ** 2))
        signal += -0.2 * np.exp(-((t - (schlag + 0.03)) ** 2) / (2 * 0.008 ** 2))
        signal += 0.3 * np.exp(-((t - (schlag + 0.25)) ** 2) / (2 * 0.04 ** 2))
        schlag += rr + rng.normal(0, 0.03)  # leichte Herzratenvariabilitaet
    signal += 0.3 * np.sin(2 * np.pi * 0.3 * t)  # Grundlinienschwankung (Atmung)
    signal += 0.05 * rng.normal(size=t.size)     # Rauschen
    return signal, fs


def bandpass(signal, fs, f_unten=5.0, f_oben=15.0, ordnung=2):
    """Butterworth-Bandpass, vorwaerts und rueckwaerts (filtfilt -> keine Phasenverschiebung)."""
    nyq = fs / 2
    b, a = butter(ordnung, [f_unten / nyq, f_oben / nyq], btype="band")
    return filtfilt(b, a, signal)


def finde_r_zacken(gefiltert, fs, rand_s=0.2):
    """Sucht R-Zacken: Mindestabstand 0,25 s (max. 240 bpm), Schwelle relativ zum Signal.

    Am Anfang und Ende des Ausschnitts ist das gefilterte Signal unzuverlaessig
    (Randeffekt des Filters, angeschnittene Schlaege). Peaks naeher als rand_s
    Sekunden am Rand werden deshalb verworfen.
    """
    schwelle = 0.35 * np.max(np.abs(gefiltert))
    # Betrag nehmen, falls die Ableitung invertiert ist
    peaks, _ = find_peaks(np.abs(gefiltert), height=schwelle, distance=int(0.25 * fs))
    rand = int(rand_s * fs)
    return peaks[(peaks >= rand) & (peaks < len(gefiltert) - rand)]


def hrv_zeitbereich(rr):
    """HRV im Zeitbereich aus RR-Intervallen (in Sekunden), Ergebnis in ms.

    SDNN  = Standardabweichung aller RR-Intervalle (Gesamtvariabilitaet)
    RMSSD = Wurzel aus dem Mittel der quadrierten Differenzen aufeinanderfolgender
            RR-Intervalle (kurzfristige, vor allem vagal gesteuerte Variabilitaet)
    Hinweis: Normalerweise rechnet man HRV nur mit Normalschlaegen und ueber
    mindestens 5 Minuten. Bei kurzen Ausschnitten oder Extrasystolen ist der Wert
    nur ein grober Anhaltspunkt.
    """
    sdnn = np.std(rr, ddof=1) * 1000
    rmssd = np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000
    return sdnn, rmssd


def main():
    parser = argparse.ArgumentParser(description="EKG-Analyse: Filter, R-Zacken, Herzfrequenz")
    parser.add_argument("--record", type=int,
                        help="MIT-BIH Record-Nummer (z. B. 100, 101, 105, 119). Ohne: Test-EKG")
    parser.add_argument("--sekunden", type=float, default=10, help="Laenge des Ausschnitts")
    parser.add_argument("--speichern", help="Abbildung als PNG speichern statt anzeigen")
    args = parser.parse_args()

    if args.record is not None:
        print(f"Lade MIT-BIH Record {args.record} von PhysioNet ...")
        signal, fs = lade_mitbih(args.record, args.sekunden)
        quelle = f"MIT-BIH Record {args.record}"
    else:
        signal, fs = test_ekg(args.sekunden)
        quelle = "Test-EKG (kuenstlich)"

    gefiltert = bandpass(signal, fs)
    peaks = finde_r_zacken(gefiltert, fs)

    rr = np.diff(peaks) / fs  # RR-Intervalle in Sekunden
    print(f"\nQuelle: {quelle}, Abtastrate {fs} Hz, {args.sekunden:g} s")
    print(f"Gefundene R-Zacken: {len(peaks)}")
    if len(rr) > 0:
        hf = 60 / rr
        print(f"Mittleres RR-Intervall: {rr.mean() * 1000:.0f} ms")
        print(f"Herzfrequenz: {hf.mean():.1f} bpm (min {hf.min():.1f}, max {hf.max():.1f})")
        if len(rr) >= 3:
            sdnn, rmssd = hrv_zeitbereich(rr)
            print(f"HRV: SDNN {sdnn:.0f} ms, RMSSD {rmssd:.0f} ms")
    else:
        print("Zu wenige R-Zacken fuer eine Herzfrequenz.")

    t = np.arange(len(signal)) / fs
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax1.plot(t, signal, lw=0.8)
    ax1.set_title(f"{quelle}: Rohsignal")
    ax1.set_ylabel("Amplitude (mV)")
    ax2.plot(t, gefiltert, lw=0.8, color="gray")
    ax2.plot(t[peaks], gefiltert[peaks], "rx", label="R-Zacken")
    ax2.set_title("Bandpass 5-15 Hz mit erkannten R-Zacken")
    ax2.set_xlabel("Zeit (s)")
    ax2.legend(loc="lower right")
    fig.tight_layout()

    if args.speichern:
        fig.savefig(args.speichern, dpi=120)
        print(f"Abbildung gespeichert: {args.speichern}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
