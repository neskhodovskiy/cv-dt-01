"""GPU selection rules of the RunPod launcher; no network needed."""
import argparse
import unittest

from runpod.runpod_research import GPU_RANK, candidates, gpu_rank, min_gpu_rank


def gpu(name, price=0.3, memory=20, centers=("EU-RO-1",)):
    return {"gpuId": name, "available": True, "secureCloud": True, "securePricePerHr": price, "memoryInGb": memory,
            "dataCenterAvailability": [{"dataCenterId": c, "stockStatus": "High"} for c in centers]}


class GpuSelectionTests(unittest.TestCase):
    def test_whole_token_matching(self):
        self.assertEqual(gpu_rank("NVIDIA RTX A4000"), GPU_RANK.index("A4000"))  # not "A40"
        self.assertEqual(gpu_rank("NVIDIA A40"), GPU_RANK.index("A40"))
        self.assertEqual(gpu_rank("NVIDIA L40S"), GPU_RANK.index("L40S"))
        self.assertEqual(gpu_rank("NVIDIA L40"), GPU_RANK.index("L40"))
        self.assertEqual(gpu_rank("NVIDIA L4"), GPU_RANK.index("L4"))
        self.assertEqual(gpu_rank("NVIDIA RTX 4000 Ada Generation"), GPU_RANK.index("RTX 4000 Ada"))
        self.assertEqual(gpu_rank("NVIDIA RTX 2000 Ada Generation"), GPU_RANK.index("RTX 2000 Ada"))
        self.assertEqual(gpu_rank("NVIDIA RTX 4000 SFF Ada Generation"), len(GPU_RANK))  # unknown

    def test_min_gpu_filters_slower_and_unknown(self):
        gpus = [gpu("NVIDIA RTX 2000 Ada Generation", 0.24), gpu("NVIDIA RTX 4000 Ada Generation", 0.26),
                gpu("NVIDIA RTX A4500", 0.25), gpu("NVIDIA A40", 0.40), gpu("NVIDIA Mystery GPU", 0.1)]
        everything = [name for *_, name in candidates(gpus, "EU-RO-1")]
        self.assertEqual(len(everything), 5)
        limited = [name for *_, name in candidates(gpus, "EU-RO-1", min_gpu_rank("RTX 4000 Ada"))]
        self.assertEqual(limited, ["NVIDIA A40", "NVIDIA RTX 4000 Ada Generation"])  # best first

    def test_price_memory_and_center_rules_still_apply(self):
        gpus = [gpu("NVIDIA A40", price=0.9), gpu("NVIDIA RTX A5000", memory=8), gpu("NVIDIA L40", centers=("US-1",))]
        self.assertEqual(candidates(gpus, "EU-RO-1", min_gpu_rank("A40")), [])

    def test_unknown_min_gpu(self):
        self.assertEqual(min_gpu_rank("rtx 4000 ada"), GPU_RANK.index("RTX 4000 Ada"))
        with self.assertRaises(argparse.ArgumentTypeError):
            min_gpu_rank("GTX 1080")


if __name__ == "__main__":
    unittest.main()
