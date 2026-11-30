"""Check SAM3 multi-prompt inference without downloading model weights."""
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image


class Batch(dict):
    def to(self, device):
        return self

    @property
    def pixel_values(self):
        return self['pixel_values']


class Mask:
    def __init__(self, pixels):
        self.pixels = np.asarray(pixels)

    def cpu(self):
        return self

    def numpy(self):
        return self.pixels


class Sam3VisionReuseTests(unittest.TestCase):
    def test_shared_encoder_and_unchanged_mask_priority(self):
        # Use the actual adapter with lightweight test doubles; no CUDA or HF token required.
        stub_torch = types.ModuleType('torch')
        stub_torch.inference_mode = lambda: lambda fn: fn
        path = Path(__file__).resolve().parents[1] / 'sam3_segmentation.py'
        spec = importlib.util.spec_from_file_location('sam3_adapter_test', path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'torch': stub_torch}):
            spec.loader.exec_module(module)

        prompts = ('text', 'logo', 'illustration', 'shape')
        # Class 2 overrides class 1 at greater confidence; class 3 ties class 2
        # and must not override it. Class 4 has no detections.
        masks = {
            'text': ([Mask([[1, 1], [0, 0]])], [np.array(.5)]),
            'logo': ([Mask([[0, 1], [1, 0]])], [np.array(.8)]),
            'illustration': ([Mask([[0, 1], [0, 0]])], [np.array(.8)]),
            'shape': ([], []),
        }
        image_calls, text_calls, encoder_calls, decoder_calls = [], [], [], []

        class Processor:
            def __call__(self, *, images=None, text=None, return_tensors):
                self_outer.assertEqual(return_tensors, 'pt')
                if images is not None:
                    self_outer.assertIsNone(text)
                    self_outer.assertEqual(images.mode, 'RGB')
                    image_calls.append(images.size)
                    return Batch(pixel_values=object())
                self_outer.assertIn(text, prompts)
                text_calls.append(text)
                return Batch(input_ids=text, attention_mask=object())

            def post_process_instance_segmentation(self, output, *, threshold, mask_threshold, target_sizes):
                self_outer.assertEqual((threshold, mask_threshold), (.5, .5))
                self_outer.assertEqual(target_sizes, [(2, 2)])
                regions, confidence = masks[output]
                return [{'masks': regions, 'scores': confidence}]

        class Model:
            def get_vision_features(self, *, pixel_values):
                features = object()
                encoder_calls.append(features)
                return features

            def __call__(self, *, vision_embeds, input_ids, attention_mask):
                self_outer.assertIs(vision_embeds, encoder_calls[-1])
                decoder_calls.append((vision_embeds, input_ids))
                return input_ids

        self_outer = self
        adapter = module.Sam3Segmenter.__new__(module.Sam3Segmenter)
        adapter.device = 'cpu'
        adapter.prompts = prompts
        adapter.processor = Processor()
        adapter.model = Model()
        with tempfile.TemporaryDirectory() as folder:
            for index in range(2):
                image_path = Path(folder) / f'image{index}.png'
                Image.new('RGB', (2, 2)).save(image_path)
                labels = adapter(image_path)
                np.testing.assert_array_equal(labels, [[1, 2], [2, 0]])
                self.assertEqual(labels.dtype, np.int32)
        self.assertEqual(len(image_calls), 2)
        self.assertEqual(len(encoder_calls), 2)
        self.assertEqual(text_calls, list(prompts) * 2)
        self.assertEqual(len(decoder_calls), 8)
        self.assertTrue(all(features is encoder_calls[0] for features, _ in decoder_calls[:4]))
        self.assertTrue(all(features is encoder_calls[1] for features, _ in decoder_calls[4:]))


if __name__ == '__main__':
    unittest.main()
