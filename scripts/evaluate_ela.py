"""
ELA modülünü bir veri seti üzerinde değerlendirir ve eski (ortalama hata)
yöntemle karşılaştırır.

Klasör yapısı (ikisinden biri):
    DATA/authentic/*.jpg  ve  DATA/tampered/*.jpg   (+ isteğe bağlı DATA/masks/<ad>.png)
    DATA/Au/*.jpg         ve  DATA/Tp/*.jpg         (CASIA v2 düzeni)

Kullanım:
    python scripts/evaluate_ela.py --data data/synthetic --out results/

Çıktılar: results/metrics.json, results/roc.png, results/predictions.csv
Not: Yalnızca JPEG dosyalar değerlendirilir (ELA JPEG'e özgüdür).
"""
import argparse
import csv
import json
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules import ela  # noqa: E402

JPEG_EXT = {".jpg", ".jpeg"}


def baseline_score(img: Image.Image) -> float:
    """Eski yöntem: q=85/90/95 ortalama fark / 255."""
    rgb = img.convert("RGB")
    errs = []
    for q in (85, 90, 95):
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        d = np.asarray(ImageChops.difference(rgb, Image.open(buf).convert("RGB")))
        errs.append(d.mean())
    return float(np.mean(errs)) / 255.0


def roc_auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    # Eşit skorlar tek eşik olarak ele alınır (çok sayıda 0 skoru var)
    thr = np.unique(s)[::-1]
    tpr = np.array([0.0] + [((s >= t) & (y == 1)).sum() / max(y.sum(), 1) for t in thr])
    fpr = np.array([0.0] + [((s >= t) & (y == 0)).sum() / max((1 - y).sum(), 1) for t in thr])
    # Ortalama sıralama ile AUC (eşit skorları doğru ele alır)
    from scipy.stats import rankdata
    r = rankdata(s)
    n1, n0 = y.sum(), (1 - y).sum()
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
    return float(auc), fpr, tpr


def metrics_at(y, s, thr):
    y, p = np.asarray(y), (np.asarray(s) >= thr).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"threshold": thr, "accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def best_threshold(y, s):
    cands = np.unique(np.round(s, 4))
    best = max(cands, key=lambda t: metrics_at(y, s, t)["accuracy"])
    return metrics_at(y, s, float(best))


def localization_hit(regions, mask_path, scale):
    """En büyük şüpheli bölge kutusu, gerçek maskeyle örtüşüyor mu?"""
    if not regions or not mask_path.exists():
        return None
    m = np.asarray(Image.open(mask_path).convert("L")) > 127
    x0, y0, x1, y1 = [int(v / scale) for v in regions[0]["bbox"]]
    box = m[y0:y1, x0:x1]
    return bool(box.size and box.mean() > 0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0, help="sınıf başına en fazla örnek (0 = hepsi)")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    au_dir = data / "authentic" if (data / "authentic").exists() else data / "Au"
    tp_dir = data / "tampered" if (data / "tampered").exists() else data / "Tp"
    mask_dir = data / "masks"

    items = []
    for label, d in ((0, au_dir), (1, tp_dir)):
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in JPEG_EXT)
        if args.limit:
            files = files[: args.limit]
        items += [(p, label) for p in files]
    print(f"{sum(1 for _, l in items if l == 0)} gerçek, "
          f"{sum(1 for _, l in items if l == 1)} sahte JPEG bulundu.")

    rows, t0 = [], time.time()
    for i, (p, label) in enumerate(items):
        img = Image.open(p)
        img.load()
        f = ela.compute_features(img)
        hit = localization_hit(f["components"], mask_dir / (p.stem + ".png"), f["scale"]) \
            if label == 1 else None
        rows.append({"file": p.name, "label": label, "score": f["score"],
                     "baseline": baseline_score(img),
                     "suspicious_ratio": f["suspicious_ratio"],
                     "regions": len(f["components"]), "loc_hit": hit})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(items)}")
    elapsed = time.time() - t0

    y = [r["label"] for r in rows]
    s_new = [r["score"] for r in rows]
    s_old = [r["baseline"] for r in rows]
    auc_new, fpr_n, tpr_n = roc_auc(y, s_new)
    auc_old, fpr_o, tpr_o = roc_auc(y, s_old)

    # Uygulamadaki karar eşikleri (core/common.verdict_from_score)
    at_065 = metrics_at(y, s_new, 0.65)
    at_035 = metrics_at(y, s_new, 0.35)
    hits = [r["loc_hit"] for r in rows if r["loc_hit"] is not None]
    detected_tp = [r for r in rows if r["label"] == 1 and r["regions"] > 0]

    result = {
        "n_authentic": int(len(y) - sum(y)), "n_tampered": int(sum(y)),
        "avg_sec_per_image": elapsed / len(rows),
        "new_method": {"auc": auc_new,
                       "at_0.35 (şüpheli+)": at_035,
                       "at_0.65 (manipüle)": at_065,
                       "best_threshold": best_threshold(y, s_new)},
        "old_method_baseline": {"auc": auc_old,
                                "best_threshold": best_threshold(y, s_old)},
        "localization": {
            "tampered_with_region": len(detected_tp),
            "largest_region_correct": sum(hits),
            "rate": (sum(hits) / len(hits)) if hits else None,
        },
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4.5), dpi=130)
    ax.plot(fpr_n, tpr_n, lw=2, label=f"Doku telafili blok ELA (AUC={auc_new:.3f})")
    ax.plot(fpr_o, tpr_o, lw=2, ls="--", label=f"Ortalama hata (eski) (AUC={auc_old:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
    ax.set_xlabel("Yanlış pozitif oranı"); ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title("ELA – ROC eğrisi"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "roc.png")

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
