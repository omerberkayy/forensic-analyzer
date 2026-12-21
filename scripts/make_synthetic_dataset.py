"""
Sentetik ekleme (splicing) test seti üretir.

Kullanım:
    python scripts/make_synthetic_dataset.py --src kaynak_fotolar/ --out data/synthetic --n 300

Her örnek için:
  * authentic/  : kamera benzeri tek sıkıştırma (q1) veya zararsız yeniden kayıt (q1 -> q2)
  * tampered/   : q1 ile sıkıştırılmış fotoğrafa başka bir fotoğraftan
                  (farklı sıkıştırma geçmişine sahip) bir parça yapıştırılıp q2 ile kaydedilir
  * masks/      : tampered görüntülerin değiştirilen bölge maskesi (PNG)

Gerçek veri setleri (CASIA v2 vb.) için bu script gerekmez; doğrudan
scripts/evaluate_ela.py kullanılır.
"""
import argparse
import csv
import random
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 384


def jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def random_crop(img: Image.Image, size: int, rng: random.Random) -> Image.Image:
    if min(img.size) < size:
        s = size / min(img.size)
        img = img.resize((int(img.width * s) + 1, int(img.height * s) + 1), Image.LANCZOS)
    x = rng.randint(0, img.width - size)
    y = rng.randint(0, img.height - size)
    out = img.crop((x, y, x + size, y + size))
    if rng.random() < 0.5:
        out = out.transpose(Image.FLIP_LEFT_RIGHT)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300, help="sınıf başına örnek sayısı")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    srcs = [Image.open(p).convert("RGB") for p in sorted(Path(args.src).iterdir())
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif"}]
    out = Path(args.out)
    for sub in ("authentic", "tampered", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    meta = []
    for i in range(args.n):
        # ---- Gerçek ----
        base = random_crop(rng.choice(srcs), SIZE, rng)
        q1 = rng.randint(80, 98)
        if rng.random() < 0.5:
            q2 = q1
            base.save(out / "authentic" / f"au_{i:04d}.jpg", quality=q1)
        else:
            q2 = rng.randint(70, 95)
            jpeg(base, q1).save(out / "authentic" / f"au_{i:04d}.jpg", quality=q2)
        meta.append({"file": f"au_{i:04d}.jpg", "label": 0, "q1": q1, "q2": q2,
                     "donor_q": "", "side": ""})

        # ---- Sahte (ekleme) ----
        host_src, donor_src = rng.sample(srcs, 2)
        q1 = rng.randint(80, 98)
        host = jpeg(random_crop(host_src, SIZE, rng), q1)
        side = rng.randint(int(SIZE * 0.15), int(SIZE * 0.35))
        donor = random_crop(donor_src, side, rng)
        # Yapıştırılan parçanın farklı bir sıkıştırma geçmişi olsun
        dq = rng.choice([None, rng.randint(60, 100)])
        if dq is not None:
            donor = jpeg(donor, dq)
        mask = Image.new("L", (side, side), 0)
        dr = ImageDraw.Draw(mask)
        if rng.random() < 0.5:
            dr.ellipse((0, 0, side - 1, side - 1), fill=255)
        else:
            dr.rectangle((0, 0, side - 1, side - 1), fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(1.5))  # yumuşak kenar
        x = rng.randint(0, SIZE - side)
        y = rng.randint(0, SIZE - side)
        host.paste(donor, (x, y), mask)
        full_mask = Image.new("L", (SIZE, SIZE), 0)
        full_mask.paste(mask, (x, y))
        q2 = rng.randint(70, 95)
        host.save(out / "tampered" / f"tp_{i:04d}.jpg", quality=q2)
        full_mask.point(lambda v: 255 if v > 127 else 0).save(
            out / "masks" / f"tp_{i:04d}.png")
        meta.append({"file": f"tp_{i:04d}.jpg", "label": 1, "q1": q1, "q2": q2,
                     "donor_q": dq if dq is not None else "raw", "side": side})

    with open(out / "metadata.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=meta[0].keys())
        w.writeheader(); w.writerows(meta)

    print(f"{args.n} gerçek + {args.n} sahte görüntü üretildi: {out}")


if __name__ == "__main__":
    main()
