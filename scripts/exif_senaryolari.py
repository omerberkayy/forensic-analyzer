"""EXIF test senaryolarını üretir ve çalıştırır.
Kullanım (repo kökünden): python scripts/exif_senaryolari.py
Çıktı: samples/exif_senaryolari/K1..K8/ ve sonuclar.json
"""
import io, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from PIL import Image, ImageDraw
from modules import exif_analysis as ex

def make_img(w=800, h=600):
    im = Image.new("RGB", (w, h), (120, 140, 160))
    d = ImageDraw.Draw(im)
    for i in range(0, w, 40):
        d.rectangle([i, (i * 7) % h, i + 30, ((i * 7) % h) + 50], fill=(i % 255, 90, 200 - i % 150))
    return im

# kameraya özgü (libjpeg standardından farklı) nicemleme tablosu
CAM_Q = [[max(1, min(255, v + 1 + (i % 3))) for i, v in enumerate(ex._STD_LUMA)],
         [max(1, min(255, 17 + (i % 5))) for i in range(64)]]

def save(im, exif=None, custom_q=False, quality=92):
    buf = io.BytesIO()
    kw = {"format": "JPEG"}
    if custom_q: kw["qtables"] = CAM_Q
    else: kw["quality"] = quality
    if exif is not None: kw["exif"] = exif
    im.save(buf, **kw)
    return buf.getvalue()

def exif_obj(make="Samsung", model="SM-S918B", software=None, orig="2026:12:01 14:03:22",
             mod=None, ew=None, eh=None):
    e = Image.Exif()
    if make: e[0x010F] = make
    if model: e[0x0110] = model
    if software: e[0x0131] = software
    if mod: e[0x0132] = mod
    ifd = e.get_ifd(0x8769)
    if orig:
        ifd[0x9003] = orig; ifd[0x9004] = orig
    if ew: ifd[0xA002] = ew
    if eh: ifd[0xA003] = eh
    return e

im = make_img()
cases = []
OUT = ROOT / "samples" / "exif_senaryolari"
def add(code, desc, data, name, truth):
    folder = OUT / code
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)          # dosya adı senaryonun parçasıdır
    r = ex.analyze((folder / name).read_bytes(), name)   # diskten yeniden oku
    cases.append(dict(code=code, desc=desc, name=name, truth=truth, score=round(r.score, 2),
                      verdict=r.verdict.value, findings=r.findings))

add("K1", "Kamera orijinali: Make/Model, çekim tarihi, kameraya özgü DQT",
    save(im, exif_obj(ew=800, eh=600), custom_q=True), "IMG_20261201_140322.jpg", "gerçek")
add("K2", "Photoshop ile kaydedilmiş: Software etiketi, 2 gün sonraki tarih, standart DQT",
    save(im, exif_obj(software="Adobe Photoshop 25.1 (Windows)", mod="2026:12:03 09:15:40", ew=800, eh=600)),
    "IMG_20261201_140322.jpg", "sahte")
add("K3", "Mobil uygulama çıktısı: EXIF silinmiş, dosya adında PSX_ imzası",
    save(im), "PSX_20261203_091540.jpg", "sahte")
add("K4", "Mesajlaşma uygulaması sıkıştırması: EXIF yok, standart ad (gerçek fotoğraf)",
    save(im), "foto_1234.jpg", "gerçek")
add("K5", "Kırpılmış kopya: kamera etiketleri duruyor, EXIF boyutu 4000x3000, gerçek 800x600",
    save(im, exif_obj(ew=4000, eh=3000), custom_q=True), "IMG_20261201_140322.jpg", "sahte")
add("K6", "Kurnaz düzenleme: Software silinmiş, tarihler ve cihaz bilgisi korunmuş, DQT kamera tablosu",
    save(im, exif_obj(ew=800, eh=600), custom_q=True), "IMG_20261201_140322.jpg", "sahte")
add("K7", "Düzenleme + üstveri temizleme: EXIF yok, standart ad",
    save(im), "olay_yeri.jpg", "sahte")
add("K8", "Elle yazılmış üstveri: gelecek tarih ve cihaz bilgisi yok",
    save(im, exif_obj(make=None, model=None, orig="2031:05:02 10:00:00", ew=800, eh=600), custom_q=True),
    "IMG_0001.jpg", "sahte")


(OUT / "sonuclar.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
for c in cases:
    print(f"{c['code']}  {c['truth']:7} {c['score']:.2f}  {c['verdict']:13} {c['name']}")
