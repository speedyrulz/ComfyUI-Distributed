"""Peak RAM of single-GPU Ultimate SD Upscale Distributed with an identity sampler.

Usage: python usdu_canvas_peak.py <batch> <size>
Prints one JSON line: input/output bytes and the peak RSS growth while the node
runs. Run in a fresh process so ru_maxrss belongs to this measurement alone.
"""
import importlib.util
import json
import resource
import sys
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location("usdu_harness_peak", Path(__file__).parent / "usdu_harness.py")
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)


def main():
    batch, size = int(sys.argv[1]), int(sys.argv[2])
    h = usdu_harness.load("nodes.distributed_upscale")

    class Node(h["nodes.distributed_upscale"].UltimateSDUpscaleDistributed):
        def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
            return tile_batch

    node = Node()
    image = torch.empty(batch, size, size, 3).uniform_(0, 1)  # in place: no temporaries
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = node.process_single_gpu(image, None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5,
                                     size // 2, size // 2, 32, 8, True, False)[0]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"input_bytes": image.nbytes, "output_bytes": result.nbytes,
                      "peak_growth_bytes": (peak - before) * 1024}))
    h.close()


if __name__ == "__main__":
    main()
