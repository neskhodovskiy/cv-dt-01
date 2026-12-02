"""Regression tests for the persistent experiment cache; no GPU or network needed."""
import ast
import contextlib
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_stats import make_split, split_metrics
from research_cache import ResultCache, matches_digest, pack_matches, pack_segmentation, unpack_masks, unpack_segmentation
from segmentation_runner import run_segmentation


NOTEBOOK = Path(__file__).resolve().parents[1] / 'image_matching_research.ipynb'
MARKERS = ('# cache-stage: common', '# cache-stage: sam3')


class ResearchCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.query = self.root / 's001.png'
        self.candidates = [self.root / 'c001_01_r.png', self.root / 'c001_02.png']
        for path in (self.query, *self.candidates):
            path.write_bytes(path.name.encode())
        self.groups = [(self.query, self.candidates)]
        self.metadata = {'url': 'https://example.com/data.zip', 'archive_sha256': 'example'}
        self.hardware = {'device': 'cuda', 'gpu': 'test GPU'}
        self.params = {'model': 'facebook/sam3', 'revision': 'abc', 'classes': [['text', 'text'], ['logo', 'logo']]}

    def make_cache(self, seed=42, hardware=None, metadata=None, notebook=NOTEBOOK):
        return ResultCache(self.root / 'cache', self.groups, metadata or self.metadata, seed,
                           hardware or self.hardware, notebook)

    def key(self, cache, params=None):
        return cache.key('SAM3', self.params if params is None else params, MARKERS, ('numpy',))

    def test_key_identity_and_invalidation(self):
        original = self.key(self.make_cache())
        self.assertIsNotNone(original)
        self.assertEqual(original, self.key(self.make_cache()))
        self.assertNotEqual(original, self.key(self.make_cache(seed=43)))
        self.assertNotEqual(original, self.key(self.make_cache(hardware={'device': 'cuda', 'gpu': 'other GPU'})))
        self.assertNotEqual(original, self.key(self.make_cache(metadata={**self.metadata, 'url': 'https://other.example.com/data.zip'})))
        self.assertNotEqual(original, self.key(self.make_cache(), {**self.params, 'revision': 'new'}))
        self.assertNotEqual(original, self.key(self.make_cache(), {**self.params, 'classes': list(reversed(self.params['classes']))}))
        with patch('research_cache.version', return_value='different'):
            self.assertNotEqual(original, self.key(self.make_cache()))
        self.candidates[0].write_bytes(b'changed image')
        self.assertNotEqual(original, self.key(self.make_cache()))

    def test_alpha_edit_does_not_change_key(self):
        original = self.key(self.make_cache())
        notebook = json.loads(NOTEBOOK.read_text())
        config = next(cell for cell in notebook['cells'] if 'ALPHA_VALUES =' in ''.join(cell['source']))
        config['source'] = ''.join(config['source']).replace('(0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75)', '(0.1, 0.9)')
        other = self.root / 'different.ipynb'
        other.write_text(json.dumps(notebook))
        self.assertEqual(original, self.key(self.make_cache(notebook=other)))
        stage = next(cell for cell in notebook['cells'] if ''.join(cell['source']).startswith('# cache-stage: sam3\n'))
        stage['source'] = ''.join(stage['source']) + '\n# changed implementation'
        other.write_text(json.dumps(notebook))
        self.assertNotEqual(original, self.key(self.make_cache(notebook=other)))

    def test_segmentation_roundtrip_and_corruption(self):
        cache = self.make_cache()
        key = self.key(cache)
        scores = {'SAM3': [[0.1, 0.9]], 'SAM3 + RAG': [[0.2, 0.8]]}
        times = {'SAM3': [0.1, 0.2], 'SAM3 + RAG': [0.2, 0.3]}
        rag = [0.1, 0.1]
        payload = pack_segmentation(scores, times, rag, 'SAM3')
        self.assertEqual(cache.load('SAM3', key, cache.validate_segmentation)[1]['status'], 'miss')
        stored = cache.store('SAM3', key, payload)
        self.assertTrue(stored['stored'])
        loaded, info = cache.load('SAM3', key, cache.validate_segmentation)
        self.assertEqual(info['status'], 'hit')
        self.assertEqual(info['created_at_utc'], stored['created_at_utc'])
        self.assertEqual(unpack_segmentation(loaded, 'SAM3'), (scores, times, rag))
        cache_file = cache.root / 'SAM3' / (key + '.npz')
        cache_file.write_bytes(b'not an archive')
        self.assertEqual(cache.load('SAM3', key, cache.validate_segmentation)[1]['status'], 'miss')
        bad = {**payload, 'nodes': np.array([[0.5]])}
        cache.store('SAM3', key, bad)
        self.assertEqual(cache.load('SAM3', key, cache.validate_segmentation)[1]['status'], 'miss')
        new_key = self.key(cache, {**self.params, 'revision': 'new'})
        self.assertEqual(cache.load('SAM3', new_key, cache.validate_segmentation)[1]['status'], 'miss')

    def test_matches_roundtrip_empty_points_and_geometry_dependency(self):
        cache = self.make_cache()
        points = [[(np.array([[1, 2]], dtype=np.float32), np.array([[3, 4]], dtype=np.float32)),
                   (np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32))]]
        payload = pack_matches(points, [0.1, 0.3])
        cache.validate_matches(payload)
        key = cache.key('LoMa-R', {'weights': 'example'}, ('# cache-stage: loma',), ('numpy',))
        cache.store('LoMa-R', key, payload)
        reused, info = cache.load('LoMa-R', key, cache.validate_matches)
        self.assertEqual(info['status'], 'hit')
        restored, times = cache.unpack_matches(reused)
        self.assertEqual(times, [0.1, 0.3])
        for actual, expected in zip(restored[0], points[0]):
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
        self.assertEqual(matches_digest(reused), matches_digest(payload))
        altered = {**payload, 'a': payload['a'] + 1}
        self.assertNotEqual(matches_digest(altered), matches_digest(payload))
        self.assertIsNotNone(matches_digest(pack_matches([[points[0][1], points[0][1]]], [0, 0])))

    def test_disabled_cache(self):
        cache = ResultCache(None, self.groups, self.metadata, 42, self.hardware, NOTEBOOK)
        self.assertIsNone(self.key(cache))
        self.assertEqual(cache.load('SAM3', None, cache.validate_segmentation)[1]['status'], 'disabled')
        self.assertEqual(cache.store('SAM3', None, {})['status'], 'disabled')
        self.assertFalse((self.root / 'cache').exists())

    def test_resume_interrupted_segmentation(self):
        groups = []
        for index in range(3):
            q = self.root / f'q{index}.png'
            candidates = [self.root / f'c{index}_{i}.png' for i in range(2)]
            for path in (q, *candidates):
                path.write_bytes(path.name.encode())
            groups.append((q, candidates))
        cache = ResultCache(self.root / 'cache', groups, self.metadata, 42, self.hardware, NOTEBOOK)
        key = self.key(cache)
        calls = []
        def segment(path):
            calls.append(path)
            return np.array([[0, 1], [1, 0]], dtype=np.int32)
        def norm(value):
            return value / np.linalg.norm(value)
        def graph(mask, classes):
            return norm(np.bincount(mask.ravel(), minlength=classes))
        def timed(fn, *args):
            return fn(*args), 1.0
        def interrupted(scores, times, rag, restored):
            raise InterruptedError('simulated pod interruption')
        args = (groups, 'SAM3', segment, 2, norm, graph, timed, cache, key)
        with self.assertRaises(InterruptedError):
            run_segmentation(*args, interrupted, lambda groups, **_: groups)
        self.assertEqual(calls.count(groups[0][0]), 2)  # Warmup plus one measured query.
        calls.clear()
        scores, times, rag, restored = run_segmentation(*args, lambda *a: None, lambda groups, **_: groups)
        self.assertEqual(restored, 1)
        self.assertNotIn(groups[0][0], calls)
        self.assertEqual(calls.count(groups[2][0]), 1)
        self.assertEqual(len(calls), 7)  # Two groups of three images + warmup.
        self.assertEqual(len(scores['SAM3']), 3)
        self.assertAlmostEqual(sum(times['SAM3']), 15.0)
        self.assertAlmostEqual(sum(times['SAM3 + RAG']), 30.0)
        calls.clear()
        changed_key = self.key(cache, {**self.params, 'revision': 'changed'})
        result = run_segmentation(*args[:-1], changed_key, lambda *a: None, lambda groups, **_: groups)
        self.assertEqual(result[-1], 0)
        self.assertEqual(len(calls), 10)

    def test_segmentation_masks_survive_resume_and_cache(self):
        from research_cache import unpack_masks
        groups = []
        for index in range(2):
            q = self.root / f'mq{index}.png'
            candidates = [self.root / f'mc{index}_{i}.png' for i in range(2)]
            for path in (q, *candidates):
                path.write_bytes(path.name.encode())
            groups.append((q, candidates))
        cache = ResultCache(self.root / 'cache', groups, self.metadata, 42, self.hardware, NOTEBOOK)
        key = self.key(cache)

        def segment(path):
            value = int(path.stem[-1])
            return np.full((8, 6), value, dtype=np.int64)

        def norm(value):
            return value / max(np.linalg.norm(value), 1e-12)

        def timed(fn, *args):
            return fn(*args), 1.0

        def interrupted(scores, times, rag, restored):
            raise InterruptedError('simulated pod interruption')

        args = (groups, 'SAM3', segment, 3, norm, lambda mask, classes: norm(np.ones(classes ** 2)), timed, cache, key)
        first = {}
        with self.assertRaises(InterruptedError):
            run_segmentation(*args, interrupted, lambda groups, **_: groups, masks=first, mask_size=4)
        masks = {}
        scores, times, rag, restored = run_segmentation(*args, lambda *a: None, lambda groups, **_: groups,
                                                        masks=masks, mask_size=4)
        self.assertEqual(restored, 1)
        self.assertEqual(len(masks), 6)  # Restored group included.
        mask, hw = masks['mc0_1.png']
        self.assertEqual((mask.shape, hw, int(mask[0, 0])), ((4, 4), (8, 6), 1))
        packed = pack_segmentation(scores, times, rag, 'SAM3', masks)
        cache.validate_segmentation(packed)
        restored_masks = unpack_masks(packed)
        np.testing.assert_array_equal(restored_masks['mq1.png'][0], masks['mq1.png'][0])
        self.assertIsNone(unpack_masks(pack_segmentation(scores, times, rag, 'SAM3')))

    def test_distinct_dataset_urls_with_same_filename(self):
        from runpod import prepare_dataset

        seen = []

        def fake_prepare(url, archive, cache_hit):
            seen.append((url, cache_hit))
            if cache_hit:
                self.assertEqual(archive.read_text(), url)
            else:
                archive.write_text(url)

        urls = ('https://one.example.com/dataset.zip', 'https://two.example.com/dataset.zip')
        with patch.object(prepare_dataset, 'prepare_archive', fake_prepare):
            for url in (*urls, *urls):
                prepare_dataset.prepare(url, self.root / 'archives')
        self.assertEqual(seen, [(urls[0], False), (urls[1], False), (urls[0], True), (urls[1], True)])

    def test_html_distinguishes_cached_measurements(self):
        from jinja2 import Environment, FileSystemLoader

        env = Environment(loader=FileSystemLoader(str(NOTEBOOK.parent)))
        html = env.get_template('results_report_template.html').render(data={
            'config': {'queries': 1, 'candidates_per_query': 2, 'device': 'cuda'},
            'run_status': 'partial',
            'stage_progress': {'SAM3': {'completed': 1, 'total': 3, 'resumed': 1}},
            'result_cache': {
                'LoMa-R': {'status': 'hit', 'key': 'cache-key', 'created_at_utc': '2026-01-01T00:00:00Z'},
                'SAM3': {'status': 'miss', 'key': 'new-key', 'stored': True},
            },
            'run_timing': {'stages_s': {'stage1': 0.05}},
        })
        self.assertIn('Кеш результатів моделей', html)
        self.assertIn('історичним вимірюванням', html)
        self.assertIn('2026-01-01T00:00:00Z', html)
        self.assertIn('cache-key', html)
        self.assertIn('Проміжний звіт', html)
        self.assertIn('Відновлено з контрольних точок', html)

    def test_notebook_warm_path_skips_model_constructors(self):
        """Run the actual stage cells against prefilled caches; model calls must fail if attempted."""
        cache = self.make_cache()
        cells = [''.join(cell['source']) for cell in json.loads(NOTEBOOK.read_text())['cells']
                 if cell['cell_type'] == 'code']
        by_marker = {src.splitlines()[0]: src for src in cells}
        base_packages = ('torch', 'torchvision', 'numpy', 'pillow')
        seg_packages = (*base_packages, 'transformers', 'huggingface-hub', 'safetensors', 'tokenizers', 'scipy')
        loma_dir = self.root / 'loma'
        loma_dir.mkdir()
        (loma_dir / '__init__.py').write_text('# mock loma')
        weights = {'loma_R.pth': 'sha1'}
        classes = {'text': 'text', 'logo': 'logo'}
        points = [[(np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32))] * 2]
        matches = pack_matches(points, [0.1, 0.2])
        segmentation = {"nodes": np.array([[0.8, 0.1]]), "graphs": np.array([[0.9, 0.2]]),
                        "node_seconds": np.array([0.1, 0.2]), "graph_seconds": np.array([0.2, 0.3]),
                        "rag_seconds": np.array([0.1, 0.1])}

        class NeverLoad:
            def __init__(self, *args, **kwargs):
                raise AssertionError('model constructor called on a cache hit')

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise AssertionError('weight loader called on a cache hit')

        class FakeInference(contextlib.ContextDecorator):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class FakeSam(NeverLoad):
            model_id = 'facebook/sam3'
            threshold = 0.5
            mask_threshold = 0.5

        loma = types.ModuleType('loma')
        loma.__file__ = str(loma_dir / '__init__.py')
        loma.LoMa = NeverLoad
        loma.LoMaR = lambda **kwargs: types.SimpleNamespace(**kwargs)
        loma_device = types.ModuleType('loma.device')
        loma_device.device = types.SimpleNamespace(type='cpu')
        loma_features = types.ModuleType('loma.features')
        loma.features = loma_features
        transformers = types.ModuleType('transformers')
        transformers.AutoImageProcessor = transformers.SegformerForSemanticSegmentation = NeverLoad
        ndimage = types.ModuleType('scipy.ndimage')
        ndimage.label = NeverLoad
        sam = types.ModuleType('sam3_segmentation')
        sam.Sam3Segmenter = FakeSam
        modules = {'loma': loma, 'loma.device': loma_device, 'loma.features': loma_features, 'transformers': transformers,
                   'scipy.ndimage': ndimage, 'sam3_segmentation': sam}
        results = {'config': {}, 'stage1': {}, 'stage2': {}, 'stage3': {},
                   'result_cache': {}, 'run_timing': {'stages_s': {}}}
        namespace = dict(
            np=np, Path=Path, time=time, result_cache=cache, results=results, groups=self.groups,
            BASE_CACHE_PACKAGES=base_packages, SEG_CACHE_PACKAGES=seg_packages,
            SEGFORMER_MODEL='segformer-test', SAM3_CLASSES=classes, SEED=42,
            torch=types.SimpleNamespace(inference_mode=FakeInference, float32='float32'),
            device=types.SimpleNamespace(type='cpu'), checkpoint_identity=lambda *_: weights,
            hf_revision=lambda _: 'immutable-test-revision', pack_matches=pack_matches,
            matches_digest=matches_digest, pack_segmentation=pack_segmentation,
            unpack_segmentation=unpack_segmentation, unpack_masks=unpack_masks, MASK_SIZE=128, display=lambda _: None,
            table=lambda methods: methods, save=lambda: None,
            LOMA_MIXED_PRECISION=False, warnings=__import__('warnings'), split_metrics=split_metrics,
            query_split=make_split([q.name for q, _ in self.groups], 0.5, 42),
        )
        common = ast.parse(by_marker['# cache-stage: common'])
        functions = [node for node in common.body if isinstance(node, ast.FunctionDef)
                     and node.name in ('cache_load', 'cache_store', 'evaluate', 'timing', 'leader')]
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<notebook helpers>', 'exec'), namespace)
        with patch('research_cache.version', return_value='test-version'), patch.dict(sys.modules, modules):
            lg_key = cache.key('LoMa-R', {'num_keypoints': 2048, 'filter_threshold': 0.1, 'weights': weights, 'mp': False,
                                         'float32_descriptor': True},
                               ('# cache-stage: common', '# cache-stage: loma'),
                               (*base_packages, 'lomatch', 'einops', 'opencv-python'),
                               [loma_dir / '__init__.py'])
            cache.store('LoMa-R', lg_key, matches)
            geo_key = cache.key('MAGSAC', {'loma_key': lg_key, 'matches': matches_digest(matches)},
                                ('# cache-stage: common', '# cache-stage: geometry'), ('numpy', 'opencv-python'))
            cache.store('MAGSAC', geo_key, {'scores': np.array([[0, 0]]), 'seconds': np.array([0.01, 0.02])})
            seg_key = cache.key('SegFormer', {'model': 'segformer-test', 'revision': 'immutable-test-revision', 'mask_size': 128},
                                ('# cache-stage: common', '# cache-stage: segformer'), seg_packages,
                                (Path('segmentation_runner.py'),))
            cache.store('SegFormer', seg_key, segmentation)
            sam_key = cache.key('SAM3', {'model': FakeSam.model_id, 'revision': 'immutable-test-revision',
                                 'classes': list(classes.items()), 'threshold': 0.5, 'mask_threshold': 0.5,
                                 'mask_size': 128},
                                ('# cache-stage: common', '# cache-stage: segformer', '# cache-stage: sam3'),
                                seg_packages, (Path('sam3_segmentation.py'), Path('segmentation_runner.py')))
            cache.store('SAM3', sam_key, segmentation)
            for stage in ('loma', 'geometry', 'segformer', 'sam3'):
                exec(by_marker['# cache-stage: ' + stage], namespace)
        self.assertEqual({name: record['status'] for name, record in results['result_cache'].items()},
                         {name: 'hit' for name in ('LoMa-R', 'MAGSAC', 'SegFormer', 'SAM3')})
        self.assertEqual(results['stage3_sam']['SAM3']['metrics']['Top-1'], 1.0)
        self.assertAlmostEqual(results['stage3_sam']['SAM3']['timing']['total_s'], 0.3)
        self.assertIn('split_metrics', results['stage3_sam']['SAM3'])
        self.assertEqual(loma_features.amp_dtype, namespace['torch'].float32)


if __name__ == '__main__':
    unittest.main()
