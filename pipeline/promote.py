"""比較新舊模型，新的比較好才換上（舊的自動備份到 models/history/）。

用法：
    python pipeline/promote.py 下載的best.pt
    python pipeline/promote.py 下載的best.pt --force   # 不比較，直接換

換版條件（在固定驗證集上，retina_masks=True）：
    新模型 mask_iou 不低於舊模型，且 boundary_iou 不低於舊模型 0.002 以上
"""
from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from common import load_config
from evaluate import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new_model")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dataset")
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cur = Path(cfg["model"])
    new = Path(args.new_model)
    ds = args.dataset or str(sorted(Path(cfg["releases_dir"]).glob("dataset_v*.zip"))[-1])

    if not args.force and cur.exists():
        print(f"在固定驗證集上比較（{Path(ds).name}），CPU 需要幾分鐘…")
        a = evaluate(str(cur), ds, cfg["imgsz"], True)
        b = evaluate(str(new), ds, cfg["imgsz"], True)
        for k in ("mask_iou", "mask_iou_p10", "boundary_iou", "fill", "missed"):
            print(f"  {k:13s} 舊 {a[k]:.3f} → 新 {b[k]:.3f}")
        print(f"  {'false_pos':13s} 舊 {a['false_pos']} → 新 {b['false_pos']}")
        if not (b["mask_iou"] >= a["mask_iou"] and b["boundary_iou"] >= a["boundary_iou"] - 0.002):
            print("\n新模型沒有比較好，不換版。（確定要換請加 --force）")
            return

    hist = Path(cfg["models_dir"]) / "history"
    hist.mkdir(parents=True, exist_ok=True)
    if cur.exists():
        n = len(list(hist.glob("v*_*.pt"))) + 1
        backup = hist / f"v{n:03d}_{datetime.now():%Y%m%d}.pt"
        shutil.move(str(cur), backup)
        print(f"舊模型備份：{backup}")
    shutil.copy2(new, cur)
    print(f"已換上新模型：{cur}")


if __name__ == "__main__":
    main()
