"""在固定驗證集上量遮罩精準度（比 mAP 更能看出邊緣準不準）。

用法：
    python pipeline/evaluate.py D:/AI_train/models/current_best.pt
    python pipeline/evaluate.py 新的best.pt --dataset D:/AI_train/data/releases/dataset_v001.zip
    python pipeline/evaluate.py A.pt B.pt          # 兩個模型並排比較

指標（每個標註的盤子）：
    mask_iou      預測遮罩 vs 標註遮罩
    boundary_iou  只比邊緣附近一圈（影像對角線 2% 寬），專看邊緣精準度
    fill          遮罩面積 / 外框面積（橢圓約 0.785，矩形 = 1.0；可看出模型是否在畫方框）
    missed        沒有被偵測到的比例
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from maskutil import iou


def boundary(m, d):
    return m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=d).astype(bool)


def load_val(dataset_zip):
    """只比盤子：資料集有「菜」類別時，菜的標註不算進來。"""
    z = zipfile.ZipFile(dataset_zip)
    names = yaml.safe_load(z.read("data.yaml")).get("names", {0: "plate"})
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    plate_ids = {str(k) for k, v in names.items() if v == "plate"} or {"0"}
    for n in sorted(z.namelist()):
        if not n.startswith("images/val/"):
            continue
        img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        gts = []
        for line in z.read(f"labels/val/{Path(n).stem}.txt").decode().splitlines():
            if line.split()[0] not in plate_ids:
                continue
            v = np.array(line.split()[1:], float).reshape(-1, 2) * [w, h]
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [v.round().astype(np.int32)], 1)
            gts.append(m > 0)
        yield n, img, gts


def evaluate(model_path, dataset_zip, imgsz, retina):
    model = YOLO(model_path)
    rows, fp = [], 0
    for _, img, gts in load_val(dataset_zip):
        h, w = img.shape[:2]
        r = model.predict(img, imgsz=imgsz, conf=0.25, retina_masks=retina, verbose=False, device="cpu")[0]
        preds = []
        if r.masks is not None:
            cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else [0] * len(r.masks)
            for k in range(len(r.masks)):
                if r.names.get(int(cls[k]), "plate") != "plate":     # 模型有「菜」類別時，只比盤子
                    continue
                pm = r.masks.data[k].cpu().numpy() > 0.5
                if pm.shape != (h, w):
                    pm = cv2.resize(pm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                preds.append(pm)
        used = set()
        d = max(1, int(round(0.02 * np.hypot(h, w))))
        for g in gts:
            best, bj = 0.0, -1
            for j, pm in enumerate(preds):
                if j not in used:
                    v = iou(g, pm)
                    if v > best:
                        best, bj = v, j
            if bj >= 0 and best >= 0.5:
                used.add(bj)
                pm = preds[bj]
                ys, xs = np.nonzero(pm)
                rows.append((best, iou(boundary(g, d), boundary(pm, d)),
                             pm.sum() / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1)), 0))
            else:
                rows.append((0.0, 0.0, np.nan, 1))
        fp += len(preds) - len(used)
    a = np.array(rows, float)
    return {"plates": len(a), "mask_iou": a[:, 0].mean(), "mask_iou_p10": np.percentile(a[:, 0], 10),
            "boundary_iou": a[:, 1].mean(), "fill": np.nanmean(a[:, 2]), "missed": a[:, 3].mean(),
            "false_pos": fp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--dataset", default=None, help="預設用 data/releases 裡最新的 dataset_v*.zip")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-retina", action="store_true")
    args = ap.parse_args()
    ds = args.dataset or str(sorted(Path("D:/AI_train/data/releases").glob("dataset_v*.zip"))[-1])
    print(f"驗證集：{ds}   retina_masks={not args.no_retina}\n")
    keys = ["plates", "mask_iou", "mask_iou_p10", "boundary_iou", "fill", "missed", "false_pos"]
    print(f"{'model':40s} " + " ".join(f"{k:>13s}" for k in keys))
    for m in args.models:
        res = evaluate(m, ds, args.imgsz, not args.no_retina)
        print(f"{Path(m).name[:40]:40s} " + " ".join(
            f"{res[k]:13d}" if isinstance(res[k], (int, np.integer)) else f"{res[k]:13.3f}" for k in keys))


if __name__ == "__main__":
    main()
