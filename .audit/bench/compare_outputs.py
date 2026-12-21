"""Compare the images of two runs saved by run_prompt.py, and summarise runs.jsonl.

    python compare_outputs.py ../runs/base/run2 ../runs/branch/run2
    python compare_outputs.py --summary ../runs/runs.jsonl

The first form prints, per image, whether the pixels are identical and else the
largest difference and the PSNR. It exits 1 if any image differs or is missing.
The second prints the median time and the peaks of each label and prompt over
its runs after the first.
"""
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def compare(dir_a, dir_b):
    a_files = {p.name for p in Path(dir_a).glob("*.png")}
    b_files = {p.name for p in Path(dir_b).glob("*.png")}
    differ = False
    for name in sorted(a_files | b_files):
        if name not in a_files or name not in b_files:
            print(f"{name}: only in {dir_a if name in a_files else dir_b}")
            differ = True
            continue
        a = np.asarray(Image.open(Path(dir_a) / name), dtype=np.int16)
        b = np.asarray(Image.open(Path(dir_b) / name), dtype=np.int16)
        if a.shape != b.shape:
            print(f"{name}: size differs {a.shape} vs {b.shape}")
            differ = True
            continue
        diff = np.abs(a - b)
        if not diff.any():
            print(f"{name}: identical")
            continue
        differ = True
        mse = float(np.mean(diff.astype(np.float64) ** 2))
        psnr = 10 * math.log10(255 ** 2 / mse)
        print(f"{name}: differs, max {int(diff.max())}, {np.count_nonzero(diff.any(axis=-1) if diff.ndim == 3 else diff)} "
              f"pixels, PSNR {psnr:.1f} dB")
    return 1 if differ else 0


def summary(path):
    groups = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        run = json.loads(line)
        key = (run["prompt"], json.dumps(run.get("settings", {}), sort_keys=True), ",".join(run["workers"]), run["label"])
        groups.setdefault(key, []).append(run)
    for (prompt, settings, workers, label), runs in sorted(groups.items()):
        later = [r for r in runs if r["run"] > 1 and r["status"] == "success"] or runs
        seconds = statistics.median(r["seconds"] for r in later)
        gpu = {}
        rss = {}
        for r in later:
            for k, v in r["gpu_mib_peak"].items():
                gpu[k] = max(gpu.get(k, 0), v - r["gpu_mib_before"].get(k, 0))
            for k, v in r["rss_mib_peak"].items():
                rss[k] = max(rss.get(k, 0), v - r["rss_mib_before"].get(k, v))
        probe = {}
        for r in later:
            for url, answer in r.get("probe", {}).items():
                if "max_ms" in answer:
                    probe[url] = max(probe.get(url, 0), answer["max_ms"])
        print(f"{prompt} {settings} workers=[{workers}] {label}: {len(later)} run(s), median {seconds:.2f} s, "
              f"peak GPU growth MiB {gpu}, peak RSS growth MiB {{{', '.join(f'{k}: {v:.0f}' for k, v in rss.items())}}}, "
              f"GPU MiB held after {later[-1]['gpu_mib_after']}"
              + (f", slowest /system_stats answer ms {probe}" if probe else ""))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        summary(sys.argv[2])
    elif len(sys.argv) == 3:
        sys.exit(compare(sys.argv[1], sys.argv[2]))
    else:
        sys.exit(__doc__)
