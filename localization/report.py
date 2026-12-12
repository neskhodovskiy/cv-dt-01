"""HTML-звіт демо: один файл із вбудованими зображеннями, відкривається без коду й без інтернету."""
from __future__ import annotations

import base64
import html
import json
import os
import time
from pathlib import Path

import numpy as np

from .pipeline import MIN_INLIERS, MIN_RATIO, Result, silent_errors, stage_stats, top1

THUMB = 100
MAX_LINES = 80


def _b64(img_bgr, quality=85) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _read(path, size=None):
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA) if size else img


def matches_image(query_path, tile_path, matches, correct: bool) -> str:
    """Кадр і вибраний тайл поруч; лінії — інлаєри MAGSAC (до MAX_LINES), сірі точки — решта відповідностей."""
    import cv2
    q, t = _read(query_path), _read(tile_path)
    h = max(q.shape[0], t.shape[0])
    sq, st = h / q.shape[0], h / t.shape[0]
    q = cv2.resize(q, (round(q.shape[1] * sq), h))
    t = cv2.resize(t, (round(t.shape[1] * st), h))
    canvas = np.concatenate([q, np.full((h, 8, 3), 255, np.uint8), t], axis=1)
    off = q.shape[1] + 8
    if matches is not None:
        a, b, mask = matches
        a, b = np.asarray(a) * sq, np.asarray(b) * st
        mask = np.asarray(mask, bool) if mask is not None and len(mask) == len(a) else np.zeros(len(a), bool)
        for (x, y) in a[~mask]:
            cv2.circle(canvas, (int(x), int(y)), 2, (160, 160, 160), -1)
        idx = np.flatnonzero(mask)
        if len(idx) > MAX_LINES:
            idx = np.random.default_rng(0).choice(idx, MAX_LINES, replace=False)
        color = (60, 180, 60) if correct else (40, 40, 220)
        for i in idx:
            p, r = (int(a[i, 0]), int(a[i, 1])), (int(b[i, 0] + off), int(b[i, 1]))
            cv2.line(canvas, p, r, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, p, 3, color, -1)
            cv2.circle(canvas, r, 3, color, -1)
    return _b64(canvas)


def _fmt_ms(x):
    return f"{x:,.0f}".replace(",", " ")


def _summary_rows(by_mode: dict[str, list[Result]]) -> str:
    rows = []
    for mode, rs in by_mode.items():
        tot = np.array([r.total_ms for r in rs])
        rows.append(f"<tr><td><b>{mode}</b></td><td>{len(rs)}</td><td>{top1(rs):.2f} ({sum(r.correct for r in rs)}/{len(rs)})</td>"
                    f"<td>{sum(r.low_confidence for r in rs)}</td><td>{silent_errors(rs):.2f}</td>"
                    f"<td>{_fmt_ms(np.median(tot))}</td><td>{_fmt_ms(np.percentile(tot, 95))}</td></tr>")
    return "".join(rows)


def _stage_table(by_mode: dict[str, list[Result]]) -> str:
    stats = {mode: {r["стадія"]: r for r in stage_stats(rs)} for mode, rs in by_mode.items()}
    names = list(dict.fromkeys(s for st in stats.values() for s in st))
    head = "".join(f"<th>{m} p50</th><th>{m} p95</th>" for m in stats)
    body = []
    for s in names:
        cells = "".join(f"<td>{_fmt_ms(st[s]['p50'])}</td><td>{_fmt_ms(st[s]['p95'])}</td>" if s in st else "<td>—</td><td>—</td>"
                        for st in stats.values())
        body.append(f"<tr{' class=total' if s == 'разом' else ''}><td>{s}</td>{cells}</tr>")
    return f"<table><tr><th>стадія, мс</th>{head}</tr>{''.join(body)}</table>"


def _query_card(rs: list[Result], query_path: Path, cand_paths: list[Path]) -> str:
    first = rs[0]
    strip = []
    for i, p in enumerate(cand_paths):
        marks = []
        cls = []
        if i == first.truth:
            cls.append("truth"); marks.append("✓ правильний")
        for r in rs:
            if r.pick == i:
                cls.append("pick-ok" if r.correct else "pick-bad"); marks.append(f"вибір {r.mode}")
            if r.mode == "L0" and i in r.shortlist:
                cls.append("short")
        lg = first.lg_inliers[i]
        seg = next((f"{r.seg_scores[i]:.2f}" for r in rs if r.seg_scores), "—")
        loma = next((str(r.loma_inliers.get(i, "—")) for r in rs if r.mode == "L0"), "—")
        strip.append(f"<figure class='{' '.join(dict.fromkeys(cls))}'><img src='{_b64(_read(p, THUMB), 80)}'>"
                     f"<figcaption>#{i + 1}<br>LG {lg} · Seg {seg} · LoMa {loma}<br><b>{' · '.join(marks)}</b></figcaption></figure>")
    panels = []
    for r in rs:
        verdict = "✅ правильний тайл" if r.correct else "❌ не той тайл"
        conf = f"⚠️ низька довіра: {html.escape(r.confidence_note)}" if r.low_confidence else f"довіра: {html.escape(r.confidence_note)}"
        extra = (f"шортліст {[i + 1 for i in r.shortlist]} → LoMa-R інлаєри "
                 f"{ {k + 1: v for k, v in r.loma_inliers.items()} }" if r.mode == "L0" else "LightGlue top-1")
        panels.append(f"<div class='panel'><h4>{r.mode}: {verdict}, {_fmt_ms(r.total_ms)} мс</h4>"
                      f"<p>{conf}<br>{html.escape(extra)}</p>"
                      f"<img class='match' src='{matches_image(query_path, cand_paths[r.pick], r.matches, r.correct)}'>"
                      f"<p class='cap'>ліворуч кадр дрона, праворуч вибраний тайл #{r.pick + 1}; "
                      f"лінії — інлаєри MAGSAC</p></div>")
    return (f"<section class='query'><h3>Запит {first.query}</h3><div class='strip'>{''.join(strip)}</div>"
            f"<div class='panels'>{''.join(panels)}</div></section>")


CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;color:#222}
h1{font-size:24px} h2{margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;margin:8px 0} td,th{border:1px solid #ddd;padding:4px 10px;text-align:right}
td:first-child,th:first-child{text-align:left} tr.total td{font-weight:bold;background:#f6f6f6}
.query{border:1px solid #e3e3e3;border-radius:8px;padding:12px;margin:18px 0}
.strip{display:flex;gap:6px;overflow-x:auto} figure{margin:0;padding:3px;border:3px solid transparent;border-radius:6px;font-size:11px;text-align:center;flex:0 0 106px}
figure img{width:100px;height:100px;display:block} figure.short{background:#fff7d6}
figure.truth{border-color:#3a3} figure.pick-bad{border-color:#d33} figure.pick-ok{border-color:#3a3;box-shadow:0 0 0 2px #3a3}
.panels{display:flex;flex-wrap:wrap;gap:12px;margin-top:10px} .panel{flex:1 1 520px}
.panel h4{margin:6px 0} .panel p{margin:4px 0;font-size:13px} img.match{max-width:100%} .cap{color:#777}
.note{color:#555;font-size:13px}
"""


def write_report(path: Path, by_mode: dict[str, list[Result]], queries: list, meta: dict) -> Path:
    """by_mode: {"L0": [Result…], "L1": […]}; queries — localization.data.Query у тому ж порядку."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    for i, q in enumerate(queries):
        rs = [by_mode[m][i] for m in by_mode if i < len(by_mode[m])]
        if rs:
            cards.append(_query_card(rs, q.path, q.candidates))
    prep = meta.get("prep", {})
    docs_dir = Path(__file__).resolve().parents[1] / "docs" / "architecture"
    docs = html.escape(Path(os.path.relpath(docs_dir, path.resolve().parent)).as_posix())
    prep_txt = ", ".join(f"{k.replace('_s_per_tile', '')} {v:.2f} с/тайл" for k, v in prep.items() if k.endswith("_s_per_tile"))
    doc = f"""<!DOCTYPE html><html lang="uk"><head><meta charset="utf-8">
<title>Демо: візуальна локалізація БПЛА (ДЗ 18 × курсова)</title><style>{CSS}</style></head><body>
<h1>Візуальна локалізація БПЛА без GNSS: демо конвеєра</h1>
<p>Кадр з дрона → правильний тайл супутникової карти серед 10 кандидатів. Конвеєр і драбина деградації — з розділу
«Архітектура» (<a href="{docs}/ARCHITECTURE.md">ARCHITECTURE.md</a>, <a href="{docs}/ADR-001.md">ADR-001</a>),
моделі й параметри — з курсової.</p>
<p class="note">Набір: {html.escape(str(meta.get('data', '')))} · пристрій: {html.escape(prep.get('gpu') or prep.get('device', ''))} ·
torch {html.escape(prep.get('torch', ''))} · кадр {'JPEG q90' if meta.get('jpeg', True) else 'PNG'} · {html.escape(meta.get('finished', ''))}<br>
Підготовка карти (до місії, у час запиту не входить): {html.escape(prep_txt or '—')}, тайлів {prep.get('n_tiles', '—')};
завантаження моделей {prep.get('load_models_s', 0):.0f} с.</p>

<h2>Підсумок</h2>
<table><tr><th>рівень</th><th>запитів</th><th>Top-1</th><th>низька довіра</th><th>тихі помилки</th><th>разом p50, мс</th><th>разом p95, мс</th></tr>
{_summary_rows(by_mode)}</table>
<p class="note"><b>L0</b> — шортліст (LightGlue top-3 ∪ SegFormer top-3) → LoMa-R + MAGSAC; <b>L1</b> — лише SuperPoint + LightGlue + MAGSAC
(режим під тротлінгом GPU). «Низька довіра»: у кращого &lt; {MIN_INLIERS} інлаєрів або 1-й / 2-й &lt; {MIN_RATIO}; такий фікс
автопілоту не віддається. «Тихі помилки» — хибні фікси без цієї позначки (ціль ≤ 0.05).
На кількох запитах Top-1 — ілюстрація, а не оцінка: виміряні значення на 1 000 запитах — L0 0.748 (PNG) / 0.732 (JPEG q90),
L1 0.35 (ARCHITECTURE.md, розділ 2). Час на CPU в рази більший, ніж на RTX 4000 Ada (там L0 ≈ 589 мс на запит).</p>

<h2>Час стадій</h2>
{_stage_table(by_mode)}

<h2>Запити</h2>
<p class="note">Стрічка — 10 кандидатів у тому порядку, який бачить конвеєр (перемішано з фіксованим зерном). Зелена рамка —
правильний тайл, червона — хибний вибір, жовтий фон — шортліст L0. Під мініатюрою: LG — інлаєри LightGlue + MAGSAC, Seg — косинус
гістограм SegFormer, LoMa — інлаєри LoMa-R + MAGSAC (лише для шортліста).</p>
{''.join(cards)}
</body></html>"""
    path.write_text(doc, encoding="utf-8")
    return path


def write_json(path: Path, by_mode: dict[str, list[Result]], meta: dict) -> Path:
    """Машинний підсумок поруч зі звітом (без зображень і відповідностей)."""
    path = Path(path)
    out = {"meta": meta,
           "summary": {m: {"n": len(rs), "top1": top1(rs), "silent_errors": silent_errors(rs),
                           "low_confidence": int(sum(r.low_confidence for r in rs)), "stages_ms": stage_stats(rs)}
                       for m, rs in by_mode.items()},
           "results": {m: [{k: v for k, v in r.__dict__.items() if k != "matches"} | {"correct": r.correct, "total_ms": r.total_ms}
                           for r in rs] for m, rs in by_mode.items()}}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                    encoding="utf-8")
    return path


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
