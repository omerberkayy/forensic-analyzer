"""vaka/envanter.csv + vaka/deliller/ dosyalarından SHA-256'lı delil tablosu üretir.

Kullanım (repo kökünden):  python scripts/build_inventory.py
"""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "vaka"
COLUMNS = ["kod", "dosya", "aciklama", "hazirlayan", "gercek_durum", "beklenen_sonuc", "sha256"]


def main():
    with open(ROOT / "envanter.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        path = ROOT / "deliller" / row["dosya"]
        row["sha256"] = (hashlib.sha256(path.read_bytes()).hexdigest()
                         if path.exists() else "DOSYA YOK")
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(r[c] for c in COLUMNS) + " |" for r in rows]
    (ROOT / "delil_listesi.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} delil yazıldı: {ROOT / 'delil_listesi.md'}")


if __name__ == "__main__":
    main()
