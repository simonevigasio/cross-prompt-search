"""Rebuild <out>/summary.json from the per-layer files <out>/<variant>/layer_XX.pt.

    .venv/bin/python scripts/collect.py results/main

Missing layers are listed, not invented: the summary holds only finished layers.
"""

import json
from pathlib import Path
import sys

import torch


def collect(out: Path, expected_layers=range(13)) -> dict:
    out = Path(out)
    summary = {"config": None, "variants": {}, "missing": {}}
    for vdir in sorted(d for d in out.iterdir() if d.is_dir()):
        files = sorted(vdir.glob("layer_*.pt"))
        if not files:
            continue
        records, info = [], None
        for f in files:
            d = torch.load(f, map_location="cpu", weights_only=False)
            records.append(d["summary"])
            info = info or {"P": d["P"], "J": d["J"], "d_e": d["d_e"]}
            summary["config"] = summary["config"] or d["meta"]
        records.sort(key=lambda r: r["layer"])
        summary["variants"][vdir.name] = {**info, "layers": records}
        missing = sorted(set(expected_layers) - {r["layer"] for r in records})
        if missing:
            summary["missing"][vdir.name] = missing
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for v, data in summary["variants"].items():
        print(f"{v}: layers {[r['layer'] for r in data['layers']]}"
              + (f"  MISSING {summary['missing'][v]}" if v in summary["missing"] else ""))
    print("wrote", out / "summary.json")
    return summary


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
