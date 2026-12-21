"""只做一次的升級：加入「菜」。

1. 先備份所有標註檔（work/backups/）
2. 把原本的 COCO（base_coco）轉成一個叫 coco 的錄影場次，保留原本的 train / val / test
3. 所有新舊資料，從「挖掉菜的盤子」推算出菜的形狀（可疑的會標記，給品項頁檢查）
4. 打開 config.yaml 的 food 開關

可以重新執行：已經做完的會跳過，中斷的會接著做。
用法：python pipeline/upgrade_food.py
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common import PIPELINE_DIR, class_roles, load_config, plate_geometry, read_json, write_json
from foodinfer import infer_image
from maskutil import coco_seg_to_mask

SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}
COCO_SESSION = "coco"


def state_path(cfg) -> Path:
    return Path(cfg["sessions_dir"]).parent / "upgrade_food.json"


def is_done(cfg) -> bool:
    try:
        return bool(read_json(state_path(cfg)).get("done"))
    except Exception:
        return False


def backup(cfg) -> Path:
    root = Path(cfg["sessions_dir"])
    out = root.parent / "backups" / f"標註檔備份_升級前_{datetime.now():%Y%m%d_%H%M%S}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in root.rglob("*.json"):
            zf.write(p, p.relative_to(root).as_posix())
            n += 1
    print(f"已備份 {n} 個標註檔 → {out}")
    return out


def import_coco(cfg, coco_zip: str) -> Counter:
    """COCO zip → sessions/coco/{train,val,test}/*.jpg + *.json（LabelMe 格式，視為已人工確認）"""
    c = Counter()
    sdir = Path(cfg["sessions_dir"]) / COCO_SESSION
    sdir.mkdir(parents=True, exist_ok=True)
    write_json(sdir / "session.json", {"kind": "coco", "source": str(coco_zip),
                                       "imported": datetime.now().isoformat(timespec="seconds"),
                                       "note": "原本的人工標註（Roboflow COCO）。train／val／test 照原本的分法"})
    src = zipfile.ZipFile(coco_zip)
    thr = cfg.get("food_hull_ratio", 0.93)
    for jn in sorted(n for n in src.namelist() if n.endswith("_annotations.coco.json")):
        split = SPLIT_MAP.get(jn.split("/")[0])
        if split is None:
            continue
        (sdir / split).mkdir(exist_ok=True)
        d = json.loads(src.read(jn))
        cat = {x["id"]: x["name"] for x in d["categories"]}
        anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        base = jn.rsplit("/", 1)[0]
        for im in d["images"]:
            stem = Path(im["file_name"]).stem
            jp = sdir / split / f"{stem}.json"
            if jp.exists():
                c["skip_exists"] += 1
                continue
            raw = src.read(f"{base}/{im['file_name']}")
            ip = jp.with_suffix(".jpg")
            if Path(im["file_name"]).suffix.lower() in (".jpg", ".jpeg"):
                ip.write_bytes(raw)
            else:
                cv2.imwrite(str(ip), cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
            h, w = im["height"], im["width"]
            shapes, gid = [], 0
            for a in anns[im["id"]]:
                if cat[a["category_id"]] != "plate":
                    continue
                g = plate_geometry(coco_seg_to_mask(a["segmentation"], h, w), thr)
                if g is None:
                    c["empty_mask"] += 1
                    continue
                gid += 1
                shapes += [{"label": "plate", "points": p.astype(float).tolist(), "group_id": gid,
                            "shape_type": "polygon", "flags": {"has_food": g["has_food"]},
                            "description": "原始人工標註"} for p in g["outers"]]
                shapes += [{"label": "food", "points": q.astype(float).tolist(), "group_id": gid,
                            "shape_type": "polygon", "flags": {}, "description": "盤子中間的菜（從遮罩的洞自動產生）"}
                           for q in g["holes"]]
            write_json(jp, {"version": "5.0.0", "flags": {"reviewed": True, "discard": False}, "shapes": shapes,
                            "imagePath": ip.name, "imageData": None, "imageHeight": h, "imageWidth": w,
                            "meta": {"session": COCO_SESSION, "bucket": split, "source": "coco",
                                     "original_file": im["file_name"]}})
            c[f"images_{split}"] += 1
    return c


def infer_all(cfg) -> Counter:
    roles = class_roles(cfg)
    roles.setdefault("food", "food")
    thr = cfg.get("food_hull_ratio", 0.93)
    tot = Counter()
    files = sorted(Path(cfg["sessions_dir"]).glob("*/*/*.json"))
    for k, jp in enumerate(files, 1):
        d = read_json(jp)
        if d.get("flags", {}).get("discard") or "shapes" not in d:
            continue
        img = cv2.imread(str(jp.with_suffix(".jpg")))
        if img is None:
            continue
        ev = jp.parent.parent.name == COCO_SESSION and jp.parent.name in ("val", "test")
        st = infer_image(d, img, roles, thr, eval_split=ev)
        if not st.get("already"):
            write_json(jp, d)
        tot.update(st)
        if k % 200 == 0:
            print(f"  推算菜：{k}/{len(files)}", flush=True)
    return tot


def enable_food(cfg_path: Path) -> bool:
    lines = cfg_path.read_text(encoding="utf-8").splitlines()
    changed = False
    for i, ln in enumerate(lines):
        if re.match(r"\s+food:\s*\{", ln) and "enabled: false" in ln:
            lines[i] = ln.replace("enabled: false", "enabled: true", 1)
            changed = True
    if changed:
        cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg_path = Path(args.config) if args.config else PIPELINE_DIR / "config.yaml"
    cfg = load_config(cfg_path)
    sp = state_path(cfg)
    state = read_json(sp) if sp.exists() else {}
    if state.get("done"):
        print("已經升級過了（要重做請先刪掉", sp, "）")
        return

    print("1/4 備份標註檔")
    if not state.get("backup"):
        state["backup"] = str(backup(cfg))
        write_json(sp, state)
    else:
        print("  已備份過：", state["backup"])

    print("2/4 把原本的 COCO 轉成「coco」場次（保留 train／val／test）")
    coco = cfg.get("base_coco")
    if coco and Path(coco).exists():
        c = import_coco(cfg, coco)
        print(f"  train {c['images_train']}、val {c['images_val']}、test {c['images_test']} 張"
              + (f"（已存在跳過 {c['skip_exists']}）" if c["skip_exists"] else ""))
    else:
        print("  config 沒有 base_coco，或檔案不存在，跳過")

    print("3/4 推算每個盤子上的菜")
    t = infer_all(cfg)
    print(f"  處理 {t['images']} 張（之前做過 {t['already']} 張），推算出 {t['food']} 塊菜，"
          f"其中可疑 {t['suspect']} 塊；看起來有菜卻推算不出來的盤子 {t['suspect_missing']} 個")

    print("4/4 打開 config 的 food 開關")
    print("  已打開" if enable_food(cfg_path) else "  原本就是開的")

    state.update({"done": True, "finished": datetime.now().isoformat(timespec="seconds"),
                  "food": t["food"], "suspect": t["suspect"], "suspect_missing": t["suspect_missing"]})
    write_json(sp, state)
    print(f"\n升級完成：推算出 {t['food']} 塊菜，要看的有 {t['suspect'] + t['suspect_missing']} 塊"
          f"（可疑的，加上 val／test 評分用的）。")
    print("請到「審查標註」，左上角選「檢查推算的菜」：對的按空白鍵，錯的修改或刪掉。可以分幾次做，不擋訓練。")
    print("提醒：之後訓練出來的模型會多一個「菜」類別。換到正式系統前，要先把 plate_detect 設成只收盤子。")


if __name__ == "__main__":
    main()
