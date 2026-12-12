#!/usr/bin/env python3
"""Демо конвеєра візуальної локалізації БПЛА (ДЗ 18 × курсова).

Для кожного запиту: кадр дрона (JPEG q90) → L0 (шортліст SegFormer + LightGlue → LoMa-R + MAGSAC)
і/або L1 (лише LightGlue + MAGSAC) → вибраний тайл серед 10 кандидатів, час кожної стадії, позначка
«низька довіра». В кінці — Top-1, p50 / p95 і HTML-звіт із зображеннями відповідностей.

    python demo.py                                  # demo_data/, L0 і L1, звіт у demo_out/
    python demo.py --mode L1                        # лише легкий рівень (працює й на Intel Mac)
    python demo.py --data dataset --queries 20      # перші 20 запитів повного набору курсової
    python demo.py --names s002 s005                # вибрані запити

Перший запуск завантажує ваги (SegFormer з Hugging Face, SuperPoint / LightGlue / LoMa-R з GitHub).
"""
import argparse
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from localization import MODES, Localizer, load_queries, stage_stats, top1, silent_errors  # noqa: E402
from localization.report import now, write_json, write_report  # noqa: E402


def _ms(x):
    return f"{x:,.0f}".replace(",", " ")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "demo_data", help="набір у форматі курсової (queries/, candidates/)")
    p.add_argument("--mode", choices=[*MODES, "both"], default="both", help="рівень драбини: L0, L1 або обидва")
    p.add_argument("--queries", type=int, default=None, help="скільки перших запитів узяти (типово — усі)")
    p.add_argument("--names", nargs="*", default=None, help="лише ці запити, напр. s002 s005")
    p.add_argument("--png", action="store_true", help="подавати кадр PNG замість JPEG q90")
    p.add_argument("--device", default="auto", help="лише для L1: cpu, cuda, mps (L0 бере пристрій LoMa-R)")
    p.add_argument("--out", type=Path, default=ROOT / "demo_out", help="тека для demo_report.html і demo_results.json")
    a = p.parse_args(argv)

    modes = MODES if a.mode == "both" else (a.mode,)
    queries = load_queries(a.data, a.queries, a.names)
    print(f"Набір {a.data}: {len(queries)} запитів × 10 кандидатів; рівні {', '.join(modes)}; "
          f"кадр {'PNG' if a.png else 'JPEG q90'}", flush=True)

    loc = Localizer(modes, jpeg=not a.png, device=a.device)
    t0 = time.perf_counter()
    print("Завантажую моделі…", flush=True)
    loc.load()
    print(f"  пристрій {loc.prep['device']}{' ' + loc.prep['gpu'] if loc.prep.get('gpu') else ''}, torch {loc.prep['torch']}, "
          f"{loc.prep['load_models_s']:.0f} с", flush=True)
    tiles = [c for q in queries for c in q.candidates]
    print(f"Підготовка карти: ознаки {len(tiles)} тайлів (до місії, у час запиту не входить)…", flush=True)
    per_tile = loc.prepare_tiles(tiles, progress=lambda n, k: print(f"\r  {n}/{k}", end="", flush=True))
    print("\n  " + ", ".join(f"{k.replace('_s_per_tile', '')} {v:.2f} с/тайл" for k, v in per_tile.items()), flush=True)

    by_mode = {m: [] for m in modes}
    for q in queries:
        for m in modes:
            r = loc.localize(q, m)
            by_mode[m].append(r)
            mark = "✅" if r.correct else "❌"
            short = f" шортліст {[i + 1 for i in r.shortlist]}" if r.shortlist else ""
            low = "  ⚠️ низька довіра" if r.low_confidence else ""
            print(f"{q.name} {m}: {mark} вибрано #{r.pick + 1} ({r.candidates[r.pick]}), правильний #{r.truth + 1};"
                  f"{short} {_ms(r.total_ms)} мс{low}", flush=True)

    print("\nПідсумок:")
    for m, rs in by_mode.items():
        st = {row["стадія"]: row for row in stage_stats(rs)}
        slow = max((s for s in st if s != "разом"), key=lambda s: st[s]["p50"])
        print(f"  {m}: Top-1 {top1(rs):.2f} ({sum(r.correct for r in rs)}/{len(rs)}), низька довіра {sum(r.low_confidence for r in rs)}, "
              f"тихі помилки {silent_errors(rs):.2f}; разом p50 {_ms(st['разом']['p50'])} мс, p95 {_ms(st['разом']['p95'])} мс; "
              f"найдовша стадія {slow} ({_ms(st[slow]['p50'])} мс p50)")
    meta = {"data": str(a.data), "modes": list(modes), "jpeg": not a.png, "prep": loc.prep, "python": platform.python_version(),
            "platform": platform.platform(), "finished": now(), "wall_s": time.perf_counter() - t0}
    report = write_report(a.out / "demo_report.html", by_mode, queries, meta)
    write_json(a.out / "demo_results.json", by_mode, meta)
    print(f"\nЗвіт: {report}\nДані: {a.out / 'demo_results.json'}")
    return by_mode


if __name__ == "__main__":
    main()
