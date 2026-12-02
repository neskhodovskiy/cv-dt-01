"""Content-addressed cache for completed stages of the image-matching experiment."""
import hashlib
import json
import os
import platform
import tempfile
import zipfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def dataset_digest(groups, metadata):
    # Hash the actual selected files, not just the URL or archive name.
    return digest_json({"url": metadata.get("url"), "archive_sha256": metadata.get("archive_sha256"),
                        "groups": [[(path.name, file_digest(path)) for path in (query, *candidates)]
                                   for query, candidates in groups]})


def hardware_identity(torch, device):
    cpu = platform.processor()
    if Path('/proc/cpuinfo').is_file():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.partition(':')[2].strip()
                break
    result = {"device": str(device), "machine": platform.machine(), "system": platform.system(),
              "release": platform.release(), "python": platform.python_version(), "cpu": cpu,
              "torch_threads": torch.get_num_threads(), "cuda": torch.version.cuda,
              "torch_default_dtype": str(torch.get_default_dtype()),
              "torch_deterministic": torch.are_deterministic_algorithms_enabled()}
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        result.update(gpu=props.name, capability=[props.major, props.minor],
                      gpu_memory=props.total_memory, cudnn=torch.backends.cudnn.version(),
                      matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_tf32=torch.backends.cudnn.allow_tf32,
                      cudnn_benchmark=torch.backends.cudnn.benchmark,
                      cudnn_deterministic=torch.backends.cudnn.deterministic)
    return result


def checkpoint_identity(torch, names=('superpoint_v1.pth', 'superpoint_lightglue_v0-1_arxiv.pth')):
    directory = Path(torch.hub.get_dir()) / 'checkpoints'
    if not all((directory / name).is_file() for name in names):
        return None
    try:
        return {name: file_digest(directory / name) for name in names}
    except OSError:
        return None


def hf_revision(model_id):
    """Resolve an immutable revision before reusing a model result."""
    from huggingface_hub import HfApi
    try:
        return HfApi().model_info(model_id, timeout=15).sha
    except Exception as exc:
        print(f'Cannot verify revision of {model_id} ({type(exc).__name__}); result cache disabled for this model.')
        return None


class ResultCache:
    def __init__(self, root, groups, metadata, seed, hardware, notebook_path):
        self.root = Path(root) if root else None
        self.counts = [len(candidates) for _, candidates in groups]
        self.pairs = sum(self.counts)
        self.context = None
        self.cells = []
        if self.root is None:
            return
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self.context = {"dataset": dataset_digest(groups, metadata), "seed": seed,
                            "hardware": hardware, "cache_code": file_digest(__file__)}
            notebook = json.loads(Path(notebook_path).read_text(encoding='utf-8'))
            self.cells = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        except (OSError, ValueError, KeyError) as exc:
            print(f'Result cache unavailable ({type(exc).__name__}); computing normally.')
            self.root = None

    @property
    def enabled(self):
        return self.root is not None

    def key(self, stage, parameters, markers, packages, extra_files=()):
        if not self.enabled or parameters is None:
            return None
        try:
            code = []
            for marker in markers:
                matches = [cell for cell in self.cells if cell.startswith(marker + '\n')]
                if len(matches) != 1:
                    raise ValueError(f'Expected one source cell for {marker}')
                code.append(matches[0])
            return digest_json({"stage": stage, "context": self.context, "parameters": parameters,
                                "code": code, "packages": {p: version(p) for p in packages},
                                "files": {str(path): file_digest(path) for path in extra_files}})
        except (OSError, ValueError, KeyError, ImportError) as exc:
            print(f'Result cache key unavailable for {stage} ({type(exc).__name__}); computing normally.')
            return None

    def load(self, stage, key, validator):
        record = {"status": "disabled" if key is None else "miss", "key": key}
        if key is None:
            return None, record
        path = self.root / stage / (key + '.npz')
        if not path.is_file():
            return None, record
        try:
            with np.load(path, allow_pickle=False) as archive:
                meta = json.loads(archive['metadata'].item())
                if meta['stage'] != stage or meta['key'] != key:
                    raise ValueError('cache metadata mismatch')
                arrays = {name: archive[name] for name in archive.files if name != 'metadata'}
            validator(arrays)
            return arrays, {"status": "hit", "key": key, "created_at_utc": meta['created_at_utc']}
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as exc:
            print(f'Ignoring invalid {stage} cache ({type(exc).__name__}).')
            return None, record

    def store(self, stage, key, arrays):
        record = {"status": "disabled" if key is None else "miss", "key": key}
        if key is None:
            return record
        folder = self.root / stage
        temporary = None
        try:
            folder.mkdir(parents=True, exist_ok=True)
            created = datetime.now(timezone.utc).isoformat()
            metadata = json.dumps({"stage": stage, "key": key, "created_at_utc": created})
            with tempfile.NamedTemporaryFile(dir=folder, suffix='.npz', delete=False) as output:
                temporary = Path(output.name)
                np.savez_compressed(output, metadata=np.array(metadata), **arrays)
            os.replace(temporary, folder / (key + '.npz'))
            record.update(stored=True, created_at_utc=created)
        except (OSError, ValueError) as exc:
            record['stored'] = False
            print(f'Could not save {stage} cache ({type(exc).__name__}); keeping computed results.')
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        return record

    def validate_times(self, values):
        if values.shape != (self.pairs,) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('invalid cached times')

    def validate_scores(self, values):
        if len(set(self.counts)) != 1 or values.shape != (len(self.counts), self.counts[0]) or not np.isfinite(values).all():
            raise ValueError('invalid cached scores')

    def validate_matches(self, arrays):
        self.validate_times(arrays['seconds'])
        a, b, offsets = arrays['a'], arrays['b'], arrays['offsets']
        if (a.ndim != 2 or a.shape[1] != 2 or b.shape != a.shape or a.dtype != np.float32
                or b.dtype != np.float32 or not np.isfinite(a).all() or not np.isfinite(b).all()
                or offsets.shape != (self.pairs + 1,) or offsets.dtype.kind not in 'iu'
                or offsets[0] != 0 or offsets[-1] != len(a) or (offsets[1:] < offsets[:-1]).any()):
            raise ValueError('invalid cached matches')

    def validate_geometry(self, arrays):
        self.validate_scores(arrays['scores'])
        self.validate_times(arrays['seconds'])

    def validate_segmentation(self, arrays):
        for name in ('nodes', 'graphs'):
            self.validate_scores(arrays[name])
        for name in ('node_seconds', 'graph_seconds', 'rag_seconds'):
            self.validate_times(arrays[name])
        if 'masks' in arrays:
            images = len(self.counts) + self.pairs
            masks, hw, names = arrays['masks'], arrays['mask_hw'], arrays['mask_names']
            if (masks.ndim != 3 or len(masks) != images or masks.dtype.kind != 'u' or hw.shape != (images, 2)
                    or names.shape != (images,) or len(set(names.tolist())) != images):
                raise ValueError('invalid cached masks')

    def unpack_matches(self, arrays):
        offsets = arrays['offsets']
        pairs = [(arrays['a'][start:end], arrays['b'][start:end]) for start, end in zip(offsets, offsets[1:])]
        groups, index = [], 0
        for count in self.counts:
            groups.append(pairs[index:index + count])
            index += count
        return groups, arrays['seconds'].tolist()


def pack_matches(groups, seconds):
    pairs = [pair for row in groups for pair in row]
    offsets = np.concatenate(([0], np.cumsum([len(a) for a, _ in pairs], dtype=np.int64)))
    return {"a": np.concatenate([a for a, _ in pairs], axis=0),
            "b": np.concatenate([b for _, b in pairs], axis=0),
            "offsets": offsets, "seconds": np.asarray(seconds, dtype=np.float64)}


def matches_digest(arrays):
    digest = hashlib.sha256()
    for name in ('a', 'b', 'offsets'):
        value = np.ascontiguousarray(arrays[name])
        digest.update(str(value.shape).encode())
        digest.update(value.dtype.str.encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def pack_segmentation(scores, times, rag_times, model, masks=None):
    arrays = {"nodes": np.asarray(scores[model]), "graphs": np.asarray(scores[model + ' + RAG']),
              "node_seconds": np.asarray(times[model]), "graph_seconds": np.asarray(times[model + ' + RAG']),
              "rag_seconds": np.asarray(rag_times)}
    if masks:
        names = list(masks)
        arrays.update(masks=np.stack([masks[n][0] for n in names]),
                      mask_hw=np.asarray([masks[n][1] for n in names], dtype=np.int64),
                      mask_names=np.asarray(names))
    return arrays


def unpack_masks(arrays):
    """{image name: (label map, (height, width))}, or None for caches without masks."""
    if 'masks' not in arrays:
        return None
    return {str(name): (mask, tuple(int(v) for v in hw))
            for name, mask, hw in zip(arrays['mask_names'], arrays['masks'], arrays['mask_hw'])}


def unpack_segmentation(arrays, model):
    return ({model: arrays['nodes'].tolist(), model + ' + RAG': arrays['graphs'].tolist()},
            {model: arrays['node_seconds'].tolist(), model + ' + RAG': arrays['graph_seconds'].tolist()},
            arrays['rag_seconds'].tolist())
