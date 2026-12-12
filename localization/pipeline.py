"""Конвеєр візуальної локалізації БПЛА з ДЗ 18 («Архітектура»), побудований на моделях курсової.

Задача: кадр з дрона 512 × 512 → правильний тайл супутникової карти серед 10 кандидатів, які дає
попереднє положення з INS.

Рівні драбини деградації (docs/architecture/ARCHITECTURE.md, розділ 7):

* **L0** — повний конвеєр, найкращий результат курсової: шортліст «SuperPoint + LightGlue top-3 ∪
  гістограма класів SegFormer top-3», переранжований LoMa-R + MAGSAC.
* **L1** — легкий режим під тротлінгом GPU: лише SuperPoint + LightGlue + MAGSAC, top-1.
  Не потребує SegFormer і LoMa-R, тож працює і на Intel Mac (профіль requirements-intel-mac.txt).

Карта відома до місії, тож усе, що стосується тайлів (гістограма SegFormer, ознаки SuperPoint,
ключові точки й дескриптори LoMa-R), рахується один раз у `prepare_tiles` («підготовка карти») і
в час запиту не входить. Стадії запиту й параметри — ті самі, що в `stages08.py` ДЗ 18, на якому
виміряно Top-1 0.748 (PNG) / 0.732 (JPEG q90) на 1 000 запитах.

Важкі залежності (torch, lightglue, lomatch, transformers) імпортуються лише в `Localizer.load`,
тому модуль імпортується і без них (тести, звіт).
"""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import Query, is_correct

SEGFORMER_MODEL = "IgorNer/segformer-b5-loveda"   # як у курсовій
SP_KEYPOINTS = 2048                               # STRENGTH_LIGHTGLUE_KEYPOINTS курсової
LOMA_KEYPOINTS, LOMA_FILTER = 2048, 0.1           # як у курсовій (float32)
TOP_LG, TOP_SEG = 3, 3                            # шортліст курсової: top-3 ∪ top-3
JPEG_QUALITY = 90                                 # кадр іде радіоканалом як JPEG q90 (ADR-001, A3)
MIN_INLIERS, MIN_RATIO = 15, 1.5                  # «низька довіра» (FMEA, рядок «Вибір тайла»)
MODES = ("L0", "L1")
STAGES = ("receive", "segformer", "seg_rank", "sp_extract", "lightglue", "lg_magsac",
          "shortlist", "loma", "loma_magsac")
STAGES_USED = {"L0": STAGES, "L1": ("receive", "sp_extract", "lightglue", "lg_magsac", "shortlist")}


@dataclass
class Result:
    """Результат одного запиту на одному рівні."""
    query: str
    mode: str
    candidates: list[str]
    truth: int                                   # позиція правильного кандидата
    pick: int                                    # позиція вибраного
    ms: dict[str, float]                         # час кожної стадії, мс
    lg_inliers: list[int]                        # інлаєри MAGSAC на відповідностях LightGlue, 10 значень
    seg_scores: list[float] = field(default_factory=list)   # косинус гістограм SegFormer (L0)
    shortlist: list[int] = field(default_factory=list)
    loma_inliers: dict[int, int] = field(default_factory=dict)  # позиція → інлаєри LoMa-R (L0)
    low_confidence: bool = False
    confidence_note: str = ""
    matches: tuple | None = None                 # (точки кадру, точки тайла, маска інлаєрів) для вибраного

    @property
    def correct(self) -> bool:
        return self.pick == self.truth

    @property
    def total_ms(self) -> float:
        return float(sum(self.ms.values()))


def confidence(scores: list[int]) -> tuple[bool, str]:
    """«Низька довіра»: у кращого < MIN_INLIERS інлаєрів або 1-й / 2-й < MIN_RATIO."""
    s = sorted((int(x) for x in scores), reverse=True)
    best, second = s[0], (s[1] if len(s) > 1 else 0)
    ratio = best / second if second else float("inf")
    if best < MIN_INLIERS:
        return True, f"інлаєрів {best} < {MIN_INLIERS}"
    if ratio < MIN_RATIO:
        return True, f"1-й / 2-й = {best} / {second} = {ratio:.2f} < {MIN_RATIO}"
    return False, f"інлаєрів {best}, 1-й / 2-й = {'∞' if second == 0 else f'{ratio:.2f}'}"


def homography(a, b):
    """MAGSAC з тими самими параметрами, що в курсовій (research_semantic.homography)."""
    from research_semantic import homography as course_homography
    return course_homography(a, b)


class Localizer:
    """Моделі, підготовлена карта і стадії запиту.

    >>> loc = Localizer(modes=("L0", "L1"))
    >>> loc.load(); loc.prepare_tiles(tiles)
    >>> result = loc.localize(query, "L0")
    """

    def __init__(self, modes=MODES, jpeg: bool = True, device: str = "auto"):
        self.modes = tuple(modes)
        assert set(self.modes) <= set(MODES), self.modes
        self.full = "L0" in self.modes
        self.jpeg = jpeg
        self.device_name = device
        self.m: dict = {}
        self.tiles: dict = {}
        self.prep: dict = {}
        shm = Path("/dev/shm")
        self.rx = (shm if shm.is_dir() else Path(tempfile.gettempdir())) / "uav_query.jpg"

    # --- моделі -------------------------------------------------------------------------
    def load(self):
        if self.m:
            return self
        import torch
        from lightglue import LightGlue, SuperPoint
        from lightglue.utils import load_image

        t0 = time.perf_counter()
        torch.manual_seed(42)
        m = self.m
        if self.full:
            import loma.features
            from loma import LoMa, LoMaR
            from loma.device import device as loma_device
            if self.device_name not in ("auto", loma_device.type):
                raise RuntimeError(f"LoMa-R сам вибирає пристрій ({loma_device}); для L0 залиште --device auto")
            dev = loma_device
            loma.features.amp_dtype = torch.float32          # як LOMA_MIXED_PRECISION = False у курсовій
            m["loma"] = LoMa(LoMaR(num_keypoints=LOMA_KEYPOINTS, filter_threshold=LOMA_FILTER, mp=False)).eval()
            from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
            m["proc"] = AutoImageProcessor.from_pretrained(SEGFORMER_MODEL)
            m["seg"] = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_MODEL).eval().to(dev)
        elif self.device_name == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(self.device_name)
        m["dev"] = dev
        m["sp"] = SuperPoint(max_num_keypoints=SP_KEYPOINTS).eval().to(dev)
        m["lg"] = LightGlue(features="superpoint").eval().to(dev)
        m["load_image"] = load_image
        self.prep.update(device=str(dev), torch=torch.__version__, load_models_s=time.perf_counter() - t0,
                         gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
        return self

    def _sync(self):
        import torch
        dev = self.m["dev"].type
        if dev == "cuda":
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()

    def _segment(self, path) -> np.ndarray:
        """Маска SegFormer (LoveDA) → нормована гістограма класів."""
        from PIL import Image
        m = self.m
        with Image.open(path) as img:
            image = img.convert("RGB")
        inputs = m["proc"](images=image, return_tensors="pt").to(m["dev"])
        out = m["seg"](**inputs)
        mask = m["proc"].post_process_semantic_segmentation(out, target_sizes=[(image.height, image.width)])[0]
        h = np.bincount(mask.cpu().numpy().ravel(), minlength=m["seg"].config.num_labels).astype(np.float64)
        return h / max(np.linalg.norm(h), 1e-12)

    # --- підготовка карти (до місії) --------------------------------------------------------
    def prepare_tiles(self, tiles, progress=None) -> dict:
        """Ознаки тайлів: SuperPoint завжди, гістограма SegFormer і LoMa-R — для L0. Повертає с/тайл."""
        import torch
        self.load()
        m, tiles = self.m, sorted({Path(t) for t in tiles} - set(self.tiles))
        timing = {"superpoint": 0.0, "segformer": 0.0, "loma": 0.0}
        with torch.inference_mode():
            for n, t in enumerate(tiles, 1):
                f = {}
                t0 = time.perf_counter()
                f["sp"] = m["sp"].extract(m["load_image"](str(t)).to(m["dev"])); self._sync()
                timing["superpoint"] += time.perf_counter() - t0
                if self.full:
                    t0 = time.perf_counter()
                    f["hist"] = self._segment(t); self._sync()
                    timing["segformer"] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    f["loma"] = m["loma"].detect_and_describe(str(t)); self._sync()
                    timing["loma"] += time.perf_counter() - t0
                self.tiles[t] = f
                if progress:
                    progress(n, len(tiles))
        per_tile = {f"{k}_s_per_tile": v / max(len(tiles), 1) for k, v in timing.items() if v}
        self.prep.update(per_tile, n_tiles=len(self.tiles))
        return per_tile

    # --- запит ---------------------------------------------------------------------------
    def localize(self, query: Query, mode: str = "L0") -> Result:
        """Усі стадії одного запиту; час кожної — perf_counter із синхронізацією GPU."""
        import cv2
        import torch
        if mode not in self.modes:
            raise ValueError(f"рівень {mode} не завантажено (modes={self.modes})")
        self.load()
        missing = [c for c in query.candidates if c not in self.tiles]
        if missing:
            self.prepare_tiles(missing)
        m, light, cands = self.m, mode == "L1", query.candidates
        cv2.setRNGSeed(42)
        ms, c = {}, {}

        def stage(name, fn):
            t0 = time.perf_counter()
            with torch.inference_mode():
                fn()
            self._sync()
            ms[name] = (time.perf_counter() - t0) * 1000

        def receive():                     # приймач пише кадр у /dev/shm; моделі читають його звідти
            if self.jpeg:
                ok, buf = cv2.imencode(".jpg", cv2.imread(str(query.path)), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                self.rx.write_bytes(buf.tobytes())
                c["path"] = str(self.rx)
            else:
                c["path"] = str(query.path)

        def segformer():
            c["qhist"] = self._segment(c["path"])

        def seg_rank():                    # косинус гістограм кадру й тайлів → top-3
            c["seg"] = np.array([float(c["qhist"] @ self.tiles[t]["hist"]) for t in cands])
            c["seg_top"] = list(np.argsort(-c["seg"], kind="stable")[:TOP_SEG])

        def sp_extract():
            c["qsp"] = m["sp"].extract(m["load_image"](c["path"]).to(m["dev"]))

        def lightglue():                   # LightGlue кадр × 10 тайлів
            pairs = []
            for t in cands:
                f1 = self.tiles[t]["sp"]
                mt = m["lg"]({"image0": c["qsp"], "image1": f1})["matches"][0]
                pairs.append((c["qsp"]["keypoints"][0][mt[:, 0]].cpu().numpy(),
                              f1["keypoints"][0][mt[:, 1]].cpu().numpy()))
            c["lg_pairs"] = pairs

        def lg_magsac():                   # бал дешевого матчера — інлаєри MAGSAC
            c["lg"] = np.array([int(homography(a, b)[1].sum()) for a, b in c["lg_pairs"]])

        def shortlist():
            lg_top = list(np.argsort(-c["lg"], kind="stable")[:1 if light else TOP_LG])
            c["short"] = sorted(int(x) for x in set(lg_top) | set(c.get("seg_top", [])))
            if light:
                c["pick"] = int(lg_top[0])

        def loma():                        # LoMa-R лише на шортлісті; ознаки тайлів готові
            from loma.loma import filter_matches, to_pixel_coords
            pairs = []
            k0, d0, h0, w0 = m["loma"].detect_and_describe(c["path"])
            for j in c["short"]:
                k1, d1, h1, w1 = self.tiles[cands[j]]["loma"]
                out = m["loma"](k0, k1, d0, d1)
                m0 = filter_matches(out["scores"], LOMA_FILTER)[0]
                valid = m0[0] > -1
                i, jj = torch.where(valid)[0], m0[0][valid]
                pairs.append((to_pixel_coords(k0[0][i], h0, w0).cpu().numpy(),
                              to_pixel_coords(k1[0][jj], h1, w1).cpu().numpy()))
            c["loma_pairs"] = pairs

        def loma_magsac():                 # MAGSAC на відповідностях LoMa-R → вибраний тайл
            c["loma"] = [int(homography(a, b)[1].sum()) for a, b in c["loma_pairs"]]
            c["pick"] = c["short"][int(np.argmax(c["loma"]))]

        funcs = {"receive": receive, "segformer": segformer, "seg_rank": seg_rank, "sp_extract": sp_extract,
                 "lightglue": lightglue, "lg_magsac": lg_magsac, "shortlist": shortlist, "loma": loma,
                 "loma_magsac": loma_magsac}
        for name in STAGES_USED[mode]:
            stage(name, funcs[name])

        if light:
            low, note = confidence(c["lg"])
            a, b = c["lg_pairs"][c["pick"]]
        else:
            low, note = confidence(c["loma"])
            a, b = c["loma_pairs"][c["short"].index(c["pick"])]
        _, mask = homography(a, b)
        return Result(query=query.name, mode=mode, candidates=[p.name for p in cands], truth=query.truth,
                      pick=int(c["pick"]), ms=ms, lg_inliers=[int(x) for x in c["lg"]],
                      seg_scores=[float(x) for x in c.get("seg", [])], shortlist=c["short"] if not light else [],
                      loma_inliers=dict(zip(c["short"], c["loma"])) if not light else {},
                      low_confidence=low, confidence_note=note, matches=(a, b, mask))


def stage_stats(results: list[Result]) -> list[dict]:
    """p50 / p95 / максимум кожної стадії й разом, мс."""
    if not results:
        return []
    names = [s for s in STAGES if any(s in r.ms for r in results)]
    rows = []
    for s in [*names, "разом"]:
        x = np.array([r.total_ms if s == "разом" else r.ms.get(s, 0.0) for r in results])
        rows.append({"стадія": s, "p50": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())})
    return rows


def top1(results: list[Result]) -> float:
    return float(np.mean([r.correct for r in results])) if results else float("nan")


def silent_errors(results: list[Result]) -> float:
    """Частка хибних фіксів без позначки «низька довіра» (NFR «Тихі помилки», ціль ≤ 0.05)."""
    return float(np.mean([(not r.correct) and not r.low_confidence for r in results])) if results else float("nan")


__all__ = ["Localizer", "Result", "MODES", "STAGES", "stage_stats", "top1", "silent_errors", "confidence", "is_correct"]
