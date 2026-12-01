#!/usr/bin/env python3
"""
Espiral áurea sobre imágenes (rectángulo dorado, la curva de "Steel Ball Run").

Subes una imagen y la app prueba las 8 orientaciones posibles de la espiral
áurea (en distintas posiciones y tamaños dentro de la imagen). Se queda con la
que mejor sigue los bordes de la imagen y la dibuja encima.

Uso:
    pip install -r requirements.txt
    python app.py
    -> abre http://127.0.0.1:5000
"""
import io
import os
import re
import threading
import uuid
from collections import OrderedDict

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from PIL import Image, ImageOps

PHI = (1 + 5 ** 0.5) / 2          # proporción áurea ≈ 1.618
MAX_WORK_SIDE = 2000              # lado máximo (px) con el que se trabaja y se exporta
MAX_ANALYSIS_SIDE = 720           # lado máximo (px) del mapa de bordes para buscar
MAX_STORED = 10                   # imágenes guardadas en memoria a la vez
SCALES = (1.0, 0.85, 0.7, 0.55, 0.45)   # tamaños a probar (fracción del máximo que cabe)
GRID = 7                          # posiciones a probar por eje

Image.MAX_IMAGE_PIXELS = 80_000_000

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024


# --------------------------------------------------------------------------
# Geometría de la espiral áurea
# --------------------------------------------------------------------------
def _canonical(levels=16, total=40):
    """
    Rectángulo áureo [0, PHI] x [0, 1]. Se le va quitando un cuadrado (izquierda,
    arriba, derecha, abajo, ...) y en cada cuadrado se dibuja un cuarto de círculo.
    Devuelve (puntos de la espiral, cuadrados, 'ojo' donde converge la espiral).
    """
    x, y, w, h = 0.0, 0.0, PHI, 1.0
    arcs, squares = [], []
    for i in range(total):
        side = min(w, h)
        c = i % 4
        if c == 0:      # cuadrado a la izquierda
            x0, y0 = x, y
            nx, ny, nw, nh = x + side, y, w - side, h
        elif c == 1:    # arriba
            x0, y0 = x, y
            nx, ny, nw, nh = x, y + side, w, h - side
        elif c == 2:    # derecha
            x0, y0 = x + w - side, y
            nx, ny, nw, nh = x, y, w - side, h
        else:           # abajo
            x0, y0 = x, y + h - side
            nx, ny, nw, nh = x, y, w, h - side
        x1, y1 = x0 + side, y0 + side

        if i < levels:
            squares.append((x0, y0, x1, y1))
            # (centro del arco, inicio, fin) según la posición en el ciclo
            (cx, cy), (sx, sy), (ex, ey) = {
                0: ((x1, y1), (x0, y1), (x1, y0)),
                1: ((x0, y1), (x0, y0), (x1, y1)),
                2: ((x0, y0), (x1, y0), (x0, y1)),
                3: ((x1, y0), (x1, y1), (x0, y0)),
            }[c]
            a0 = np.arctan2(sy - cy, sx - cx)
            a1 = np.arctan2(ey - cy, ex - cx)
            d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi      # ±90°
            n = max(12, int(side * 600))
            ang = a0 + d * np.linspace(0.0, 1.0, n)
            arc = np.column_stack([cx + side * np.cos(ang), cy + side * np.sin(ang)])
            arcs.append(arc if not arcs else arc[1:])

        x, y, w, h = nx, ny, nw, nh

    eye = (x + w / 2, y + h / 2)
    return np.vstack(arcs), squares, eye


def _transform(pts, k):
    """
    Aplica la orientación k (0..7) a puntos del rectángulo canónico y los
    normaliza a [0,1]x[0,1]. k = 4*transponer + 2*espejo_x + espejo_y.
    """
    t, fx, fy = k // 4, (k // 2) % 2, k % 2
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2).copy()
    if t:
        p = p[:, ::-1].copy()
    W, H = (1.0, PHI) if t else (PHI, 1.0)
    if fx:
        p[:, 0] = W - p[:, 0]
    if fy:
        p[:, 1] = H - p[:, 1]
    return p / np.array([W, H])


_CANON = _canonical()


def _build_geo(k):
    spiral, squares, eye = _CANON
    t, fx, fy = k // 4, (k // 2) % 2, k % 2
    sp = _transform(spiral, k)
    sq = []
    for (x0, y0, x1, y1) in squares:
        c = _transform(np.array([[x0, y0], [x1, y1]]), k)
        sq.append((c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()))
    e = _transform(np.array([eye]), k)[0]
    cw = (t + fx + fy) % 2 == 0
    label = "{} · {} · ojo {}-{}".format(
        "Vertical" if t else "Horizontal",
        "horario" if cw else "antihorario",
        "arriba" if e[1] < 0.5 else "abajo",
        "izquierda" if e[0] < 0.5 else "derecha",
    )
    return {
        "spiral": sp,
        "squares": sq,
        "eye": (float(e[0]), float(e[1])),
        "aspect": (1 / PHI) if t else PHI,   # ancho / alto del rectángulo
        "label": label,
    }


GEO = [_build_geo(k) for k in range(8)]


# --------------------------------------------------------------------------
# Búsqueda: ¿qué espiral sigue mejor los bordes de la imagen?
# --------------------------------------------------------------------------
def _edge_field(rgb):
    """Mapa de bordes suavizado (tolerancia de unos px) a resolución reducida."""
    h, w = rgb.shape[:2]
    s = min(1.0, MAX_ANALYSIS_SIDE / max(h, w))
    small = rgb
    if s < 1.0:
        small = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))),
                           interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ref = float(np.percentile(mag, 99)) + 1e-6
    mag = np.clip(mag / ref, 0.0, 1.0)
    sigma = max(1.5, 0.006 * max(small.shape[:2]))
    return cv2.GaussianBlur(mag, (0, 0), sigma)


def _max_fit(k, fw, fh):
    """Rectángulo áureo más grande (ancho, alto) que cabe en la imagen."""
    asp = GEO[k]["aspect"]
    if fw / fh >= asp:
        return fh * asp, float(fh)
    return float(fw), fw / asp


def _candidates(k, fw, fh, modo):
    """Rectángulos (x, y, w, h) a probar para la orientación k, en px del mapa."""
    if modo == "marco":                      # espiral estirada al marco completo
        yield (0.0, 0.0, float(fw), float(fh))
        return
    bw, bh = _max_fit(k, fw, fh)
    for s in SCALES:
        rw, rh = bw * s, bh * s
        sx, sy = fw - rw, fh - rh
        xs = [sx / 2] if sx < 2 else np.linspace(0, sx, GRID)
        ys = [sy / 2] if sy < 2 else np.linspace(0, sy, GRID)
        for y in ys:
            for x in xs:
                yield (float(x), float(y), rw, rh)


def _score(field, k, rect):
    fh, fw = field.shape
    x, y, w, h = rect
    p = GEO[k]["spiral"]
    xs = np.clip(np.rint(x + p[:, 0] * w).astype(int), 0, fw - 1)
    ys = np.clip(np.rint(y + p[:, 1] * h).astype(int), 0, fh - 1)
    return float(field[ys, xs].mean())


def _refine(field, k, rect, min_w):
    """Afina la mejor posición/tamaño de la rejilla moviéndola en pasos cada vez menores."""
    fh, fw = field.shape
    x, y, w, h = rect
    best = _score(field, k, rect)
    step = 0.06
    for _ in range(300):
        if step <= 0.004:
            break
        improved = False
        for dx, dy, ds in ((step, 0, 0), (-step, 0, 0), (0, step, 0),
                           (0, -step, 0), (0, 0, step), (0, 0, -step)):
            nw, nh = w * (1 + ds), h * (1 + ds)
            nx = x + dx * w - (nw - w) / 2
            ny = y + dy * h - (nh - h) / 2
            if nx < 0 or ny < 0 or nx + nw > fw or ny + nh > fh or nw < min_w:
                continue
            s = _score(field, k, (nx, ny, nw, nh))
            if s > best + 1e-9:
                best, x, y, w, h = s, nx, ny, nw, nh
                improved = True
        if not improved:
            step /= 2
    return best, (x, y, w, h)


def analizar(rgb, modo="buscar"):
    H, W = rgb.shape[:2]
    field = _edge_field(rgb)
    fh, fw = field.shape
    flat = float(field.max()) < 1e-3
    base = max(float(field.mean()), 1e-6)
    ix, iy = W / fw, H / fh                  # del mapa a la imagen de trabajo

    results = []
    for k in range(8):
        best = None
        for rect in _candidates(k, fw, fh, modo):
            sc = _score(field, k, rect)
            if best is None or sc > best[0]:
                best = (sc, rect)
        if modo != "marco":
            best = _refine(field, k, best[1], 0.4 * _max_fit(k, fw, fh)[0])
        sc, (x, y, w, h) = best
        eu, ev = GEO[k]["eye"]
        results.append({
            "orient": k,
            "label": GEO[k]["label"],
            "score": round(sc, 4),
            "lift": 1.0 if flat else round(sc / base, 3),
            "rect": [round(x * ix, 1), round(y * iy, 1), round(w * ix, 1), round(h * iy, 1)],
            "eye": [round((x + eu * w) * ix, 1), round((y + ev * h) * iy, 1)],
        })
    best_k = max(range(8), key=lambda i: results[i]["score"])
    return {"results": results, "best": best_k}


# --------------------------------------------------------------------------
# Dibujo
# --------------------------------------------------------------------------
def render(rgb, k, rect, opts, scale=1.0):
    img = rgb
    if scale != 1.0:
        img = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rect = tuple(v * scale for v in rect)
    out = img.copy()
    H, W = out.shape[:2]
    x, y, w, h = rect
    geo = GEO[k]
    th = max(1, int(round(opts["grosor"] * max(W, H) / 1000.0)))
    color = opts["color"]

    def px(pts):
        return np.asarray(pts, dtype=np.float64).reshape(-1, 2) * np.array([w, h]) + np.array([x, y])

    def box(img_, u0, v0, u1, v1, col, t):
        a = px([[u0, v0]])[0]
        b = px([[u1, v1]])[0]
        cv2.rectangle(img_, (int(round(a[0])), int(round(a[1]))),
                      (int(round(b[0])), int(round(b[1]))), col, t, cv2.LINE_AA)

    # capa semitransparente: cuadros y rectángulo
    if opts["cuadros"] or opts["rect"]:
        ov = out.copy()
        thin = max(1, th // 2)
        if opts["cuadros"]:
            for (u0, v0, u1, v1) in geo["squares"][:11]:
                box(ov, u0, v0, u1, v1, (255, 255, 255), thin)
        if opts["rect"]:
            box(ov, 0.0, 0.0, 1.0, 1.0, color, thin)
        out = cv2.addWeighted(ov, 0.6, out, 0.4, 0)

    if opts["espiral"]:
        poly = np.rint(px(geo["spiral"]) * 16).astype(np.int32).reshape(-1, 1, 2)
        sh = out.copy()                       # sombra suave para que se vea sobre cualquier fondo
        cv2.polylines(sh, [poly], False, (0, 0, 0), th + max(2, th), cv2.LINE_AA, 4)
        out = cv2.addWeighted(sh, 0.5, out, 0.5, 0)
        cv2.polylines(out, [poly], False, color, th, cv2.LINE_AA, 4)

    if opts["ojo"]:
        e = px([geo["eye"]])[0]
        c = (int(round(e[0])), int(round(e[1])))
        r = max(3, int(round(2.5 * th)))
        cv2.circle(out, c, r + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, c, r, color, -1, cv2.LINE_AA)
    return out


def _encode(arr, fmt):
    buf = io.BytesIO()
    im = Image.fromarray(arr)
    if fmt == "png":
        im.save(buf, "PNG")
        return buf.getvalue(), "image/png"
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue(), "image/jpeg"


# --------------------------------------------------------------------------
# Almacén en memoria y utilidades
# --------------------------------------------------------------------------
_STORE = OrderedDict()
_LOCK = threading.Lock()


def _put(entry):
    img_id = uuid.uuid4().hex[:12]
    with _LOCK:
        _STORE[img_id] = entry
        while len(_STORE) > MAX_STORED:
            _STORE.popitem(last=False)
    return img_id


def _get(img_id):
    with _LOCK:
        entry = _STORE.get(img_id)
        if entry is not None:
            _STORE.move_to_end(img_id)
        return entry


def _load_image(file_storage):
    try:
        im = Image.open(file_storage.stream)
        im.load()
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGBA")
    except Exception:
        raise ValueError("No pude leer la imagen. Usa un JPG, PNG o WEBP válido.")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    im = Image.alpha_composite(bg, im).convert("RGB")
    if min(im.size) < 64:
        raise ValueError("La imagen es muy pequeña (mínimo 64 px por lado).")
    if max(im.size) > MAX_WORK_SIDE:
        im.thumbnail((MAX_WORK_SIDE, MAX_WORK_SIDE), Image.LANCZOS)
    return np.asarray(im).copy()


# --------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------
@app.errorhandler(413)
def too_big(_e):
    return jsonify(error="La imagen pesa demasiado (máximo 25 MB)."), 413


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.get("/fondo.jpg")
def fondo():
    """Imagen de fondo: debe llamarse fondo.jpg y estar junto a app.py."""
    return send_from_directory(BASE_DIR, "fondo.jpg", max_age=86400)


@app.get("/favicon.ico")
def favicon():
    return Response(status=204)


@app.post("/api/analizar")
def api_analizar():
    modo = request.form.get("modo", "buscar")
    if modo not in ("buscar", "marco"):
        modo = "buscar"
    up = request.files.get("imagen")
    if up is not None and up.filename:
        try:
            rgb = _load_image(up)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        entry = {"rgb": rgb}
        img_id = _put(entry)
    else:
        img_id = request.form.get("id", "")
        entry = _get(img_id) if img_id else None
        if entry is None:
            return jsonify(error="Sube una imagen primero."), 400

    out = analizar(entry["rgb"], modo)
    entry["res"] = out["results"]
    h, w = entry["rgb"].shape[:2]
    return jsonify(id=img_id, width=w, height=h, modo=modo, **out)


def _flag(name, default):
    v = request.args.get(name)
    return default if v is None else v == "1"


@app.get("/api/render/<img_id>")
def api_render(img_id):
    entry = _get(img_id)
    if entry is None:
        return Response("Imagen no encontrada. Vuelve a subirla.", status=404)
    k = request.args.get("k", 0, type=int)
    if not 0 <= k <= 7:
        return Response("Orientación inválida.", status=400)

    H, W = entry["rgb"].shape[:2]
    vals = [request.args.get(n, type=float) for n in ("x", "y", "w", "h")]
    if any(v is None for v in vals):
        res = entry.get("res")
        vals = res[k]["rect"] if res else [0, 0, W, H]
    x, y, w, h = vals
    if w < 8 or h < 8 or w > 4 * W or h > 4 * H:
        return Response("Rectángulo inválido.", status=400)

    color_hex = request.args.get("color", "ffc400")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", color_hex):
        color_hex = "ffc400"
    color = tuple(int(color_hex[i:i + 2], 16) for i in (0, 2, 4))

    opts = {
        "cuadros": _flag("cuadros", True),
        "espiral": _flag("espiral", True),
        "rect": _flag("rect", False),
        "ojo": _flag("ojo", True),
        "grosor": min(12.0, max(0.5, request.args.get("grosor", 3.0, type=float))),
        "color": color,
    }
    scale = 1.0
    mx = request.args.get("max", type=int)
    if mx and 32 <= mx <= 4000:
        scale = min(1.0, mx / max(W, H))

    data, mime = _encode(render(entry["rgb"], k, (x, y, w, h), opts, scale),
                         "png" if request.args.get("fmt") == "png" else "jpg")
    resp = Response(data, mimetype=mime)
    if request.args.get("dl") == "1":
        ext = "png" if mime == "image/png" else "jpg"
        resp.headers["Content-Disposition"] = 'attachment; filename="espiral_aurea.%s"' % ext
    return resp


# --------------------------------------------------------------------------
# Página
# --------------------------------------------------------------------------
PAGE = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Espiral áurea</title>
<style>
:root{--bg:#0e1014;--panel:rgba(23,26,33,.88);--line:#2a2f3a;--text:#e9ecf2;--mute:#9099a8;--gold:#ffc400;
  --fondo-opacidad:.22} /* sube o baja este número (0 a 1) para cambiar la opacidad del fondo */
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.fondo{position:fixed;inset:0;z-index:0;pointer-events:none;background:url(/fondo.jpg) center top/cover no-repeat;opacity:var(--fondo-opacidad)}
@media (min-width:900px){.fondo{left:auto;width:68.7vh;max-width:100%;background-size:cover;background-position:center;-webkit-mask-image:linear-gradient(90deg,transparent,#000 40%);mask-image:linear-gradient(90deg,transparent,#000 40%)}}
main{position:relative;z-index:1;max-width:1100px;margin:0 auto;padding:28px 16px 60px}
h1{margin:0 0 4px;font-size:1.7rem}
h1 span{color:var(--gold)}
.sub{color:var(--mute);margin:0 0 22px}
.drop{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;border:2px dashed var(--line);border-radius:14px;padding:30px 16px;text-align:center;cursor:pointer;background:var(--panel);transition:border-color .15s}
.drop:hover,.drop.over,.drop:focus-visible{border-color:var(--gold);outline:none}
.drop small{color:var(--mute)}
.controls{display:flex;flex-wrap:wrap;gap:12px 22px;align-items:center;margin:18px 0 8px;padding:14px 16px;background:var(--panel);border:1px solid var(--line);border-radius:12px}
.controls label{display:flex;align-items:center;gap:7px;font-size:.92rem}
select,input[type=color]{background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px;font:inherit}
input[type=color]{padding:2px;width:38px;height:30px}
input[type=range]{accent-color:var(--gold)}
input[type=checkbox]{accent-color:var(--gold);width:16px;height:16px}
#status{min-height:1.6em;color:var(--mute);margin:8px 0}
#status.err{color:#ff7b7b}
#viewer{display:none}
#main{display:block;max-width:100%;max-height:75vh;margin:0 auto;border-radius:10px;border:1px solid var(--line);background:#000}
.actions{display:flex;gap:10px;justify-content:center;margin:14px 0 4px}
.btn{background:var(--gold);color:#16130a;border:0;border-radius:9px;padding:9px 16px;font:inherit;font-weight:600;cursor:pointer;text-decoration:none}
h2{font-size:1.1rem;margin:30px 0 10px}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.card{position:relative;background:var(--panel);border:2px solid var(--line);border-radius:12px;padding:0;overflow:hidden;cursor:pointer;color:inherit;text-align:left;font:inherit}
.card:hover{border-color:#4a5262}
.card.sel{border-color:var(--gold)}
.card img{display:block;width:100%;height:150px;object-fit:contain;background:#000}
.card .meta{padding:8px 10px;display:flex;justify-content:space-between;gap:8px;font-size:.85rem}
.card .meta span{color:var(--gold);font-weight:700;white-space:nowrap}
.badge{position:absolute;top:8px;left:8px;background:var(--gold);color:#16130a;font-size:.72rem;font-weight:700;padding:2px 8px;border-radius:99px}
.note{color:var(--mute);font-size:.88rem;margin-top:22px}
.tributo{margin:0 0 22px;padding:14px 18px;border-left:4px solid var(--gold);background:rgba(23,26,33,.82);border-radius:0 12px 12px 0}
.tributo small{display:block;color:var(--gold);letter-spacing:.14em;text-transform:uppercase;font-weight:700;font-size:.72rem;margin-bottom:4px}
.tributo p{margin:0}
footer{margin-top:34px;color:var(--mute);font-size:.8rem;text-align:center}
</style>
</head>
<body>
<div class="fondo" aria-hidden="true"></div>
<main>
  <h1>Espiral <span>áurea</span></h1>
  <p class="sub">Sube una imagen y mira dónde encaja el rectángulo dorado (φ ≈ 1.618) con su espiral.</p>

  <section class="tributo">
    <small>Dedicatoria</small>
    <p>Esta espiral áurea existe por <b>JoJo's Bizarre Adventure: Steel Ball Run</b>, de Hirohiko Araki. En esa historia la «rotación» sigue el rectángulo dorado: una curva que gira sin fin hacia su centro. Esta página busca esa misma espiral escondida en cualquier imagen.</p>
  </section>

  <label class="drop" id="drop" for="file" tabindex="0">
    <b>Arrastra una imagen aquí o haz clic para elegirla</b>
    <small>JPG, PNG o WEBP · máx. 25 MB</small>
  </label>
  <input type="file" id="file" accept="image/*" hidden>

  <div class="controls">
    <label>Modo
      <select id="modo">
        <option value="buscar">Buscar la mejor posición</option>
        <option value="marco">Ajustar al marco completo</option>
      </select>
    </label>
    <label><input type="checkbox" id="espiral" checked> Espiral</label>
    <label><input type="checkbox" id="cuadros" checked> Cuadros</label>
    <label><input type="checkbox" id="rect"> Rectángulo</label>
    <label><input type="checkbox" id="ojo" checked> Ojo</label>
    <label>Grosor <input type="range" id="grosor" min="1" max="10" step="0.5" value="3"></label>
    <label>Color <input type="color" id="color" value="#ffc400"></label>
  </div>

  <div id="status" role="status"></div>

  <section id="viewer">
    <img id="main" alt="Imagen con la espiral áurea dibujada">
    <div class="actions"><a class="btn" id="dl" href="#">Descargar PNG</a></div>
    <h2>Las 8 orientaciones</h2>
    <div id="grid"></div>
    <p class="note">El número (×) indica cuánto más sobre los bordes de la imagen pasa la curva respecto al promedio de la imagen: ×1.00 es lo esperable al azar. Mide coincidencia visual, no demuestra que el autor haya usado la proporción áurea; casi cualquier foto tiene alguna espiral que encaja un poco.</p>
  </section>

  <footer>Proyecto de fans sin fines de lucro, sin relación con Hirohiko Araki ni Shueisha. La imagen de fondo pertenece a sus autores.</footer>
</main>

<script>
const $ = s => document.querySelector(s);
const st = { id: null, results: [], best: 0, k: 0 };

function setStatus(msg, err) { const s = $('#status'); s.textContent = msg; s.className = err ? 'err' : ''; }

function qs(mult) {
  const g = parseFloat($('#grosor').value) * (mult || 1);
  return ['cuadros', 'espiral', 'rect', 'ojo'].map(n => n + '=' + ($('#' + n).checked ? 1 : 0)).join('&')
    + '&grosor=' + g + '&color=' + $('#color').value.slice(1);
}
function url(k, extra, mult) {
  const r = st.results[k].rect;
  return '/api/render/' + st.id + '?k=' + k + '&x=' + r[0] + '&y=' + r[1] + '&w=' + r[2] + '&h=' + r[3]
    + '&' + qs(mult) + (extra || '');
}
function drawMain() {
  if (!st.id) return;
  $('#main').src = url(st.k, '&max=1600');
  $('#dl').href = url(st.k, '&fmt=png&dl=1');
}
function drawThumbs() {
  document.querySelectorAll('.card').forEach(c => {
    c.querySelector('img').src = url(+c.dataset.k, '&max=360', 2.2);
  });
}
function markSel() {
  document.querySelectorAll('.card').forEach(c => c.classList.toggle('sel', +c.dataset.k === st.k));
}
function buildGrid() {
  const g = $('#grid'); g.innerHTML = '';
  [...st.results].sort((a, b) => b.score - a.score).forEach(r => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'card'; b.dataset.k = r.orient;
    b.innerHTML = (r.orient === st.best ? '<div class="badge">Mejor ajuste</div>' : '')
      + '<img alt=""><div class="meta"><div>' + r.label + '</div><span>×' + r.lift.toFixed(2) + '</span></div>';
    b.addEventListener('click', () => { st.k = r.orient; markSel(); drawMain(); });
    g.appendChild(b);
  });
}

async function analyze(file) {
  const fd = new FormData();
  fd.append('modo', $('#modo').value);
  if (file) fd.append('imagen', file); else if (st.id) fd.append('id', st.id); else return;
  setStatus('Analizando…');
  try {
    const res = await fetch('/api/analizar', { method: 'POST', body: fd });
    const data = await res.json().catch(() => ({ error: 'Respuesta inválida del servidor.' }));
    if (!res.ok) throw new Error(data.error || 'Error al analizar la imagen.');
    st.id = data.id; st.results = data.results; st.best = data.best; st.k = data.best;
    buildGrid(); markSel();
    $('#viewer').style.display = 'block';
    drawMain(); drawThumbs();
    const b = st.results[st.best];
    setStatus('Mejor ajuste: ' + b.label + ' (×' + b.lift.toFixed(2) + ')');
  } catch (e) {
    setStatus(e.message, true);
  }
}

const drop = $('#drop'), fileInput = $('#file');
fileInput.addEventListener('change', () => { if (fileInput.files[0]) analyze(fileInput.files[0]); });
drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => {
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith('image/')) analyze(f); else setStatus('Eso no parece una imagen.', true);
});
$('#modo').addEventListener('change', () => { if (st.id) analyze(); });
$('#main').addEventListener('error', () => setStatus('No se pudo dibujar la imagen. Vuelve a subirla.', true));

let timer;
['cuadros', 'espiral', 'rect', 'ojo', 'grosor', 'color'].forEach(n =>
  $('#' + n).addEventListener('input', () => {
    clearTimeout(timer);
    timer = setTimeout(() => { drawMain(); drawThumbs(); }, 180);
  }));
</script>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
