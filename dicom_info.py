"""
dicom_info.py - DICOM-Bilder (CT/MRT) auslesen und darstellen.

Was das Programm macht:
  1. Liest eine DICOM-Datei ein (oder eine Beispieldatei aus pydicom).
  2. Gibt die wichtigsten Metadaten aus (Modalitaet, Hersteller, Pixelgroesse ...).
  3. Rechnet CT-Bilder in Hounsfield-Einheiten (HU) um.
  4. Zeigt das Bild mit Fensterung (Window/Level) und ein Histogramm.

Aufruf:
  python dicom_info.py                      # Beispiel-CT aus pydicom
  python dicom_info.py --beispiel mr        # Beispiel-MRT aus pydicom
  python dicom_info.py --datei bild.dcm     # eigene DICOM-Datei
  python dicom_info.py --fenster weichteil  # Fenster-Voreinstellung (nur CT)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pydicom
from pydicom.data import get_testdata_file

# Typische CT-Fenster: (Fensterzentrum C, Fensterbreite W) in HU
FENSTER = {
    "weichteil": (40, 400),
    "lunge": (-600, 1500),
    "knochen": (400, 1800),
}


def lade_dicom(datei=None, beispiel="ct"):
    """Laedt eine DICOM-Datei. Ohne Datei wird eine Beispieldatei genommen."""
    if datei is None:
        name = "CT_small.dcm" if beispiel == "ct" else "MR_small.dcm"
        datei = get_testdata_file(name)
    return pydicom.dcmread(datei)


def zeige_metadaten(ds):
    """Gibt die wichtigsten DICOM-Tags aus. Fehlende Tags -> 'k. A.'."""
    felder = {
        "Modalitaet": "Modality",
        "Hersteller": "Manufacturer",
        "Geraetemodell": "ManufacturerModelName",
        "Untersuchte Region": "BodyPartExamined",
        "Bildgroesse (Zeilen)": "Rows",
        "Bildgroesse (Spalten)": "Columns",
        "Pixelgroesse [mm]": "PixelSpacing",
        "Schichtdicke [mm]": "SliceThickness",
        "Rescale Slope": "RescaleSlope",
        "Rescale Intercept": "RescaleIntercept",
    }
    print("\n--- DICOM-Metadaten ---")
    for beschreibung, tag in felder.items():
        print(f"{beschreibung:22s}: {ds.get(tag, 'k. A.')}")
    print("(Patientendaten werden bewusst NICHT ausgegeben.)\n")


def in_hounsfield(ds):
    """Rechnet die gespeicherten Pixelwerte in HU um: HU = Wert * Slope + Intercept."""
    bild = ds.pixel_array.astype(np.float64)
    slope = float(ds.get("RescaleSlope", 1))
    intercept = float(ds.get("RescaleIntercept", 0))
    return bild * slope + intercept


def fensterung(bild, zentrum, breite):
    """Window/Level: Werte ausserhalb [C - W/2, C + W/2] werden abgeschnitten."""
    unten = zentrum - breite / 2
    oben = zentrum + breite / 2
    return np.clip(bild, unten, oben)


def main():
    parser = argparse.ArgumentParser(description="DICOM-Bilder auslesen und darstellen")
    parser.add_argument("--datei", help="Pfad zu einer DICOM-Datei (.dcm)")
    parser.add_argument("--beispiel", choices=["ct", "mr"], default="ct",
                        help="Beispieldatei aus pydicom, wenn keine Datei angegeben ist")
    parser.add_argument("--fenster", choices=FENSTER.keys(), default="weichteil",
                        help="Fenster-Voreinstellung fuer CT")
    parser.add_argument("--speichern", help="Abbildung als PNG speichern statt anzeigen")
    args = parser.parse_args()

    ds = lade_dicom(args.datei, args.beispiel)
    zeige_metadaten(ds)

    if ds.get("Modality") == "CT":
        bild = in_hounsfield(ds)
        zentrum, breite = FENSTER[args.fenster]
        angezeigt = fensterung(bild, zentrum, breite)
        titel = f"CT, Fenster '{args.fenster}' (C={zentrum}, W={breite})"
        einheit = "HU"
    else:
        # MRT hat keine Hounsfield-Einheiten: Rohwerte, Fenster aus Perzentilen
        bild = ds.pixel_array.astype(np.float64)
        unten, oben = np.percentile(bild, [1, 99])
        angezeigt = np.clip(bild, unten, oben)
        titel = f"{ds.get('Modality', '?')}, automatische Fensterung (1.-99. Perzentil)"
        einheit = "Signalintensitaet (a. u.)"

    print(f"Wertebereich: {bild.min():.0f} bis {bild.max():.0f} {einheit}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    ax1.imshow(angezeigt, cmap="gray")
    ax1.set_title(titel)
    ax1.axis("off")

    ax2.hist(bild.ravel(), bins=100, color="steelblue")
    ax2.set_title("Histogramm der Pixelwerte")
    ax2.set_xlabel(einheit)
    ax2.set_ylabel("Anzahl Pixel")
    fig.tight_layout()

    if args.speichern:
        fig.savefig(args.speichern, dpi=120)
        print(f"Abbildung gespeichert: {args.speichern}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
