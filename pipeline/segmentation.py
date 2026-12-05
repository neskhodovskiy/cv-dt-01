"""Семантична сегментація SegFormer і SAM3 та граф сегментів (етапи 3.1–3.2)."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from pipeline.experiment import SEG_CACHE_PACKAGES, timing
from research_cache import hf_revision, pack_segmentation, unpack_masks, unpack_segmentation
from segmentation_runner import run_segmentation

SEGMENTATION_FILES = (Path("pipeline/segmentation.py"), Path("segmentation_runner.py"))


@dataclass
class SegmentationRun:
    """Бали методу сегментації та його варіанта з RAG, час кожної пари і зменшені маски зображень."""
    scores: dict = field(default_factory=dict)
    times: dict = field(default_factory=dict)
    rag_times: list = field(default_factory=list)
    masks: dict = field(default_factory=dict)
    revision: str = None


def norm(x):
    x = np.asarray(x, dtype=np.float64)
    return x / max(np.linalg.norm(x), 1e-12)


def describe_graph(mask, classes):
    """Граф суміжності сегментів (RAG) як нормована гістограма пар класів, зважена довжиною межі."""
    from scipy.ndimage import label

    # Кожна 4-зв'язна компонента класу утворює окремий вузол.
    regions = np.zeros(mask.shape, dtype=np.int32)
    region_classes = [-1]
    for category in np.unique(mask):
        components, count = label(mask == category)
        present = components > 0
        regions[present] = components[present] + len(region_classes) - 1
        region_classes.extend([int(category)] * count)

    # Ребра графа — пари сусідніх пікселів різних вузлів; вага — довжина спільної межі.
    pairs = np.concatenate([
        np.stack([regions[:, :-1].ravel(), regions[:, 1:].ravel()], axis=1),
        np.stack([regions[:-1, :].ravel(), regions[1:, :].ravel()], axis=1),
    ])
    pairs = np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1)
    edges, lengths = np.unique(pairs, axis=0, return_counts=True)
    types = np.sort(np.asarray(region_classes)[edges], axis=1)
    graph = np.bincount(types[:, 0] * classes + types[:, 1], weights=lengths, minlength=classes ** 2)
    return norm(graph)


def record_segmentation(exp, stage, run):
    """Оцінює обидва варіанти (гістограма класів і + RAG) та записує їх у results[stage]."""
    for name, scores in run.scores.items():
        exp.results[stage][name] = exp.evaluate(scores, run.times[name])
        if name.endswith(" + RAG"):
            exp.results[stage][name]["rag_timing"] = timing(run.rag_times)
        exp.save()


def _progress(exp, model, stage):
    """Проміжні метрики під час довгої сегментації."""
    def update(scores, seconds, rag_seconds, resumed):
        completed = len(scores[model])
        exp.results["stage_progress"][model] = {"completed": completed, "total": len(exp.groups), "resumed": resumed}
        # Проміжні метрики й JSON — кожні 25 запитів (повна переоцінка щоразу дає O(n²) на великих наборах);
        # HTML — кожні 100. Контрольні точки запитів зберігаються окремо після кожного запиту.
        if completed % 25 and completed not in (1, len(exp.groups)):
            return
        for name, values in scores.items():
            exp.results[stage][name] = exp.evaluate(values, seconds[name])
            if name.endswith(" + RAG"):
                exp.results[stage][name]["rag_timing"] = timing(rag_seconds)
        exp.save(report=(completed == 1 or completed % 100 == 0 or completed == len(exp.groups)))
    return update


def _segment_all(exp, model, stage, segment, num_classes, key):
    """Сегментує всі групи (з контрольними точками) і кешує бали, час та маски."""
    masks = {}
    scores, times, rag_times, _ = run_segmentation(
        exp.groups, model, segment, num_classes, norm, describe_graph, exp.timed,
        exp.cache, key, _progress(exp, model, stage), tqdm, masks=masks, mask_size=exp.cfg.MASK_SIZE,
    )
    exp.cache_store(model, key, pack_segmentation(scores, times, rag_times, model, masks))
    return SegmentationRun(scores, times, rag_times, masks)


def _from_cache(cached, model):
    scores, times, rag_times = unpack_segmentation(cached, model)
    return SegmentationRun(scores, times, rag_times, unpack_masks(cached) or {})


# --- SegFormer --------------------------------------------------------------------------

def run_segformer(exp):
    """SegFormer (SEGFORMER_MODEL): гістограма площ класів і граф сегментів для кожного зображення."""
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    model_id = exp.cfg.SEGFORMER_MODEL
    revision = hf_revision(model_id) if exp.cache.enabled else None
    exp.results["config"]["segformer_revision"] = revision
    key = exp.cache_key(
        "SegFormer", {"model": model_id, "revision": revision, "mask_size": exp.cfg.MASK_SIZE} if revision else None,
        ("# cache-stage: common", "# cache-stage: segformer"),
        SEG_CACHE_PACKAGES, SEGMENTATION_FILES,
    )
    cached = exp.cache_load("SegFormer", key, exp.cache.validate_segmentation)
    if cached is not None:
        run = _from_cache(cached, "SegFormer")
    else:
        torch.manual_seed(exp.cfg.SEED)
        processor = AutoImageProcessor.from_pretrained(model_id, revision=revision or "main")
        segmenter = SegformerForSemanticSegmentation.from_pretrained(
            model_id, revision=revision or "main").eval().to(exp.device)

        @torch.inference_mode()
        def segment(path):
            # Карта класів у розмірі оригінального зображення.
            with Image.open(path) as img:
                image = img.convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(exp.device)
            outputs = segmenter(**inputs)
            mask = processor.post_process_semantic_segmentation(
                outputs, target_sizes=[(image.height, image.width)])[0]
            return mask.cpu().numpy()

        run = _segment_all(exp, "SegFormer", "stage3", segment, segmenter.config.num_labels, key)
        del segmenter, processor
        exp.free_memory()
    run.revision = revision
    return run


def segformer_labels(model_id, revision):
    """{номер класу: назва} із конфігурації моделі SegFormer (без завантаження ваг)."""
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_id, revision=revision or "main")
    return {int(k): v for k, v in config.id2label.items()}


# --- SAM3 -------------------------------------------------------------------------------

def run_sam3(exp):
    """SAM3 з текстовими підказками SAM3_CLASSES; порожній словник — етап пропущено."""
    from sam3_segmentation import Sam3Segmenter

    classes = exp.cfg.SAM3_CLASSES
    revision = hf_revision(Sam3Segmenter.model_id) if exp.cache.enabled and classes else None
    exp.results["config"].update(
        sam3_model=Sam3Segmenter.model_id, sam3_classes=classes, sam3_prompts=list(classes.values()),
        sam3_threshold=Sam3Segmenter.threshold, sam3_mask_threshold=Sam3Segmenter.mask_threshold,
        sam3_revision=revision)
    exp.results["stage3_sam"] = {}
    if not classes:
        return SegmentationRun()

    key = exp.cache_key(
        "SAM3", {"model": Sam3Segmenter.model_id, "revision": revision,
                 "classes": list(classes.items()), "threshold": Sam3Segmenter.threshold,
                 "mask_threshold": Sam3Segmenter.mask_threshold, "mask_size": exp.cfg.MASK_SIZE} if revision else None,
        ("# cache-stage: common", "# cache-stage: segformer", "# cache-stage: sam3"),
        SEG_CACHE_PACKAGES, (Path("sam3_segmentation.py"), *SEGMENTATION_FILES),
    )
    cached = exp.cache_load("SAM3", key, exp.cache.validate_segmentation)
    if cached is not None:
        run = _from_cache(cached, "SAM3")
    else:
        torch.manual_seed(exp.cfg.SEED)
        sam = Sam3Segmenter(exp.device, classes, revision=revision)
        run = _segment_all(exp, "SAM3", "stage3_sam", sam, sam.num_classes, key)
        del sam
        exp.free_memory()
    run.revision = revision
    return run


def sam3_labels(classes):
    """Клас 0 — фон (пікселі без маски), далі класи SAM3_CLASSES у заданому порядку."""
    return {0: "background", **{i: name for i, name in enumerate(classes, start=1)}}
