"""Етап 6.3 (порівняння, зафіксовані до прогону), перерахований офлайн зі збережених балів прогону.

Етап 6.3 прибрано з ноутбука в коміті 959e7ee; цей скрипт бере його код з попереднього коміту
і застосовує до балів кожного запиту з results.json. Час на пару — загальний час запиту, поділений
порівну між кандидатами (у results.json зберігається лише час запиту).

    git show 959e7ee^:pipeline/analysis.py > /tmp/analysis_old.py
    .venv/bin/python runs/cv-research-cb78bcc14f44/recompute_confirmation.py . \
        runs/cv-research-cb78bcc14f44 /tmp/analysis_old.py runs/cv-research-cb78bcc14f44/confirmation.json
"""
import json, sys, types, importlib.util
from pathlib import Path
import numpy as np
code = Path(sys.argv[1]); run = Path(sys.argv[2]); old = Path(sys.argv[3]); out = Path(sys.argv[4])
sys.path.insert(0, str(code))
from pipeline.experiment import Experiment, is_correct
from pipeline.matching import GEOMETRY
spec = importlib.util.spec_from_file_location("analysis_old", old); A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)

R = json.loads((run / "results.json").read_text())
def entry(stage, name): return R[stage][name]
base_rows = entry("stage2", GEOMETRY)["queries"]
qnames = [row["query"] for row in base_rows]
cands = {row["query"]: sorted(row["scores"]) for row in base_rows}
groups = [(Path(q), [Path(c) for c in cands[q]]) for q in qnames]

def scores(stage, name):
    rows = {row["query"]: row for row in entry(stage, name)["queries"]}
    return np.array([[rows[q]["scores"][c] for c in cands[q]] for q in qnames], float)
def seconds(stage, name):
    rows = {row["query"]: row for row in entry(stage, name)["queries"]}
    return np.repeat([rows[q]["total_s"] / len(cands[q]) for q in qnames], [len(cands[q]) for q in qnames]).astype(float)

c = R["config"]
cfg = types.SimpleNamespace(
    SEED=c["seed"], BOOTSTRAP_SAMPLES=c["bootstrap_samples"], SIGNIFICANCE_LEVEL=c["significance_level"],
    STRENGTH_SEGMENTATION=c["strength_segmentation"], STRENGTH_LIGHTGLUE=c["strength_lightglue"],
    STRENGTH_RANK_ALPHA=c["strength_rank_alpha"], STRENGTH_EVIDENCE_WEIGHT=c["strength_evidence_weight"],
    STRENGTH_EVIDENCE_INLIERS=c["strength_evidence_inliers"], STRATUM_INLIERS=R["significance_strata"]["definitions"]["stratum_inliers"],
    CONFIRMATION=True, SHORTLIST_SEGMENTATION="SegFormer", SHORTLIST_K=3, SHORTLIST_BASELINE_K=5)
exp = types.SimpleNamespace(cfg=cfg, groups=groups, results={"config": {}},
                            split={q: part for part in ("dev", "test") for q in R["split"][part]})
exp.correct = np.array([[is_correct(p) for p in cs] for _, cs in groups])
exp.query_names = lambda: qnames
exp.evaluate = lambda s, t: Experiment.evaluate(exp, s, t)

geo_scores, geo_seconds = scores("stage2", GEOMETRY), seconds("stage2", GEOMETRY)
loma_run = types.SimpleNamespace(seconds=np.zeros_like(geo_seconds))   # stage 2 times already include LoMa-R
geometry = types.SimpleNamespace(scores=geo_scores, seconds=geo_seconds)
seg_name = cfg.STRENGTH_SEGMENTATION
seg_scores = {seg_name: scores("stage3_layout", seg_name), "SegFormer": scores("stage3", "SegFormer")}
seg_times = {seg_name: seconds("stage3_layout", seg_name), "SegFormer": seconds("stage3", "SegFormer")}
extra = {}
for m in cfg.STRENGTH_LIGHTGLUE:
    name = f"{m} + LightGlue"; key = f"{name} + MAGSAC"
    extra[name] = (None, types.SimpleNamespace(scores=scores("stage6_strength", key), seconds=seconds("stage6_strength", key)))
ok = A.run_confirmation(exp, loma_run, geometry, extra, seg_scores, seg_times)
assert ok
res = {"source_run": run.name, "note": "Stage 6.3 recomputed offline from this run's saved per-query scores "
       "(code of commit 959e7ee^). Per-pair times are per-query totals split evenly across candidates.",
       "stage6_confirm": exp.results["stage6_confirm"], "confirmation": exp.results["confirmation"]}
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("saved", out)
