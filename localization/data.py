"""Запити й кандидати у форматі датасету курсової.

    <набір>/queries/s001.png …        кадри дрона
    <набір>/candidates/c001_01.png …  10 кандидатів до кожного запиту; правильний має суфікс _r

Суфікс _r бачить лише оцінювання. У наборі uavisloc_rgb_512 правильний кандидат завжди перший
(c001_01_r.png), а стабільне сортування при рівних балах вибрало б саме перший. Тому порядок
кандидатів перемішується з фіксованим зерном: результат відтворюваний і не залежить від імен файлів.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path

N_CANDIDATES = 10
SHUFFLE_SEED = 42


@dataclass
class Query:
    name: str                      # s002
    path: Path                     # кадр дрона
    candidates: list[Path] = field(default_factory=list)

    @property
    def truth(self) -> int:
        """Позиція правильного кандидата (лише для оцінювання)."""
        return next(i for i, c in enumerate(self.candidates) if is_correct(c))


def is_correct(path: Path) -> bool:
    return Path(path).stem.endswith("_r")


def load_queries(root: Path, limit: int | None = None, names: list[str] | None = None,
                 shuffle: bool = True, seed: int = SHUFFLE_SEED) -> list[Query]:
    """Запити набору root у порядку номерів; names — лише ці запити (напр. ["s002", "s005"])."""
    root = Path(root)
    qdir, cdir = root / "queries", root / "candidates"
    if not qdir.is_dir() or not cdir.is_dir():
        raise FileNotFoundError(f"{root}: потрібні папки queries/ і candidates/")
    queries = []
    for q in sorted(qdir.glob("s*.png")):
        m = re.fullmatch(r"s(\d+)", q.stem)
        if not m or (names and q.stem not in names):
            continue
        cands = sorted(cdir.glob(f"c{m.group(1)}_*.png"))
        if len(cands) != N_CANDIDATES or sum(map(is_correct, cands)) != 1:
            raise ValueError(f"{q.name}: очікую {N_CANDIDATES} кандидатів і рівно один з _r, знайдено {len(cands)}")
        if shuffle:
            random.Random(f"{seed}:{q.stem}").shuffle(cands)
        queries.append(Query(q.stem, q, cands))
        if limit and len(queries) >= limit:
            break
    if not queries:
        raise FileNotFoundError(f"{qdir}: немає запитів" + (f" з іменами {names}" if names else ""))
    return queries
