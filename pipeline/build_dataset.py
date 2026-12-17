"""建資料集：原始人工標註（COCO）+ 邊錄邊標收集的新資料 → YOLO-seg zip，全部在本機完成。

資料來源
  1. base_coco（Roboflow 匯出的 COCO，含 RLE）：保留原本 train / valid / test 切分
     → valid 是「固定驗證集」，永遠不加入自動標註
  2. work/sessions/*：
       confident/  高信心自動標註（config include_confident: true 才收）
       review/     只收「勾了 reviewed、沒勾 discard、沒有殘留 _check 框」的
     → 一律放進 train

盤子遮罩 = 同一組（group_id）的 plate 多邊形 − 同組的 food 多邊形（盤子不包含菜）
YOLO 一個物件只能一條多邊形：洞 / 碎塊用零寬度細縫接起來，並畫回遮罩逐一檢查。

用法：
    python pipeline/build_dataset.py                 # 用 config 的設定
    python pipeline/build_dataset.py --no-sessions   # 只轉原始 COCO
輸出：data/releases/dataset_vNNN.zip（有設 drive_dir 會再複製一份到 Google Drive）
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from common import enabled_classes, labelme_instances, load_config, read_json
from maskutil import coco_seg_to_mask, iou, mask_to_polygon, polygon_to_mask

SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}
MIN_ROUNDTRIP_IOU = 0.97


class Writer:
    def __init__(self, zf: zipfile.ZipFile, classes: dict, hull_thr: float):
        self.zf, self.classes, self.hull_thr = zf, classes, hull_thr
        self.stats, self.rt, self.warns = Counter(), [], []
        self.names = set()

    def _line(self, cid, mask, ref):
        poly = mask_to_polygon(mask)
        if poly is None:
            self.stats["dropped_empty"] += 1
            return None
        h, w = mask.shape
        v = iou(mask, polygon_to_mask(poly, h, w))
        self.rt.append(v)
        if v < MIN_ROUNDTRIP_IOU:
            self.warns.append((ref, round(v, 4)))
        xy = np.clip(poly / np.array([w, h]), 0, 1)
        return f"{cid} " + " ".join(f"{t:.6f}" for t in xy.flatten())

    def _has_food(self, mask):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(np.concatenate(cs))
        return mask.sum() / max(1.0, cv2.contourArea(hull)) < self.hull_thr

    def add(self, split, name, img_bytes, instances, source):
        """instances: [(plate_mask or None, [food_mask...])]"""
        if name in self.names:
            name = f"{source}_{name}"
        self.names.add(name)
        self.zf.writestr(f"images/{split}/{name}", img_bytes)
        lines = []
        for k, (pm, foods) in enumerate(instances):
            ref = f"{split}/{name}#{k}"
            if pm is not None and "plate" in self.classes and pm.any():
                ln = self._line(self.classes["plate"], pm, ref)
                if ln:
                    lines.append(ln)
                    self.stats[f"{split}_plate_{'with_food' if (foods or self._has_food(pm)) else 'empty_plate'}"] += 1
            if "food" in self.classes:
                for fm in foods:
                    ln = self._line(self.classes["food"], fm, ref + "f")
                    if ln:
                        lines.append(ln)
                        self.stats[f"{split}_food"] += 1
        self.zf.writestr(f"labels/{split}/{Path(name).stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
        self.stats[f"{split}_images"] += 1
        self.stats[f"{split}_images_from_{source}"] += 1
        if not lines:
            self.stats[f"{split}_background"] += 1


def add_coco(wr: Writer, coco_zip: str):
    src = zipfile.ZipFile(coco_zip)
    for jn in sorted(n for n in src.namelist() if n.endswith("_annotations.coco.json")):
        split = SPLIT_MAP.get(jn.split("/")[0])
        if split is None:
            continue
        d = json.loads(src.read(jn))
        cat = {c["id"]: c["name"] for c in d["categories"]}
        anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        base = jn.rsplit("/", 1)[0]
        for im in d["images"]:
            h, w = im["height"], im["width"]
            inst = []
            for a in anns[im["id"]]:
                if cat[a["category_id"]] != "plate":
                    continue
                inst.append((coco_seg_to_mask(a["segmentation"], h, w), []))
            wr.add(split, im["file_name"], src.read(f"{base}/{im['file_name']}"), inst, "coco")


def add_sessions(wr: Writer, cfg, manifest: list):
    for sdir in sorted(Path(cfg["sessions_dir"]).glob("*")):
        buckets = ["review", "empty"] + (["confident"] if cfg.get("include_confident") else [])
        for b in buckets:
            for jp in sorted((sdir / b).glob("*.json")):
                d = read_json(jp)
                flags = d.get("flags", {})
                if flags.get("discard"):
                    wr.stats["skip_discard"] += 1
                    continue
                if b == "review" and not flags.get("reviewed"):
                    wr.stats["skip_pending_review"] += 1
                    continue
                if any(s["label"] == "_check" for s in d.get("shapes", [])):
                    wr.stats["skip_has_check_box"] += 1
                    continue
                ip = jp.with_suffix(".jpg")
                if not ip.exists():
                    continue
                h, w = d["imageHeight"], d["imageWidth"]
                wr.add("train", ip.name, ip.read_bytes(), labelme_instances(d, h, w), f"session_{b}")
                manifest.append(str(jp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--coco", help="預設用 config 的 base_coco")
    ap.add_argument("--no-sessions", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    classes = enabled_classes(cfg)

    out_dir = Path(cfg["releases_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    version = len(list(out_dir.glob("dataset_v*.zip"))) + 1
    out_zip = out_dir / f"dataset_v{version:03d}.zip"
    manifest: list[str] = []

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        wr = Writer(zf, classes, cfg["food_hull_ratio"])
        add_coco(wr, args.coco or cfg["base_coco"])
        if not args.no_sessions:
            add_sessions(wr, cfg, manifest)
        data_yaml = {"path": ".", "train": "images/train", "val": "images/val",
                     "names": {v: k for k, v in sorted(classes.items(), key=lambda x: x[1])}}
        if wr.stats["test_images"]:
            data_yaml["test"] = "images/test"
        zf.writestr("data.yaml", yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False))
        rt = np.array(wr.rt) if wr.rt else np.array([1.0])
        report = {"created": datetime.now().isoformat(timespec="seconds"), "version": version,
                  "classes": classes, "counts": dict(sorted(wr.stats.items())),
                  "roundtrip_iou": {"mean": float(rt.mean()), "min": float(rt.min()),
                                    "below_threshold": len(wr.warns)},
                  "warnings": wr.warns[:200], "session_files": manifest}
        zf.writestr("build_report.json", json.dumps(report, ensure_ascii=False, indent=2))

    c = wr.stats
    tr_e, tr_f = c["train_plate_empty_plate"], c["train_plate_with_food"]
    print(json.dumps(report["counts"], ensure_ascii=False, indent=1))
    print(f"\n多邊形轉換檢查：平均 IoU {report['roundtrip_iou']['mean']:.4f}，"
          f"低於 {MIN_ROUNDTRIP_IOU} 的有 {len(wr.warns)} 個（多為遠處極小盤子，詳見 zip 內 build_report.json）")
    tot = max(1, tr_e + tr_f)
    print(f"訓練集盤子：空盤 {tr_e}（{tr_e / tot:.0%}）／有菜 {tr_f}（{tr_f / tot:.0%}）")
    if min(tr_e, tr_f) / tot < 0.2:
        print("⚠ 空盤和有菜的比例很不平均，建議多錄比較少的那種情況")
    if c["skip_pending_review"]:
        print(f"⚠ 還有 {c['skip_pending_review']} 張待審畫面沒勾 reviewed，這次沒有收進來")
    print(f"\n輸出：{out_zip}")
    if cfg.get("drive_dir"):
        dd = Path(cfg["drive_dir"]) / "releases"
        dd.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_zip, dd / out_zip.name)
        print(f"已複製到 Google Drive：{dd / out_zip.name}")


if __name__ == "__main__":
    main()
