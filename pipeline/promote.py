"""比較新舊模型，新的比較好才換上（舊的自動備份到 models/history/）。

用法：
    python pipeline/promote.py                  # 自動抓最新的 best.pt（Colab 存在 Drive 的 weights 資料夾）
    python pipeline/promote.py 某個best.pt       # 指定檔案
    python pipeline/promote.py --force          # 不比較，直接換

換版條件（在固定驗證集上，retina_masks=True）：
    新模型 mask_iou 不低於舊模型，且 boundary_iou 不低於舊模型 0.002 以上
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

from common import load_config
from evaluate import evaluate

PROD_DEFAULT = "D:/AI/plate_detect/device/plate_detector/constants.py"


def guard_production(cfg, model_path: Path):
    """新模型除了盤子還有別的類別（例如菜）時，正式系統（plate_detect）要設成只收盤子，不然菜會被當成盤子。
    設定檔 config.yaml 的 production_constants 可以改路徑；留空 = 不自動改，只提醒。"""
    import re
    from ultralytics import YOLO
    names = set(YOLO(str(model_path)).names.values())
    if names <= {"plate"}:
        return
    p = cfg.get("production_constants", PROD_DEFAULT)
    hint = ("  自己改的方法：打開 D:/AI/plate_detect/device/plate_detector/constants.py，"
            "把 INFERENCE_TARGET_CLASS 設成 \"plate\"（只收盤子）；改回 \"\" 則收全部類別。")
    print(f"\n新模型有這些類別：{sorted(names)}")
    if not p or not Path(p).exists():
        print("⚠ 正式系統要設成只收盤子，否則「菜」會被當成盤子。這次沒有自動改（找不到設定檔）。\n" + hint)
        return
    f = Path(p)
    t = f.read_bytes().decode("utf-8")          # 保留原本的換行（CRLF），只改那一行
    m = re.search(r'^INFERENCE_TARGET_CLASS\s*=\s*"([^"]*)"', t, re.M)
    if m and m.group(1) == "plate":
        print("正式系統已經設成只收盤子（INFERENCE_TARGET_CLASS = \"plate\"）")
        return
    if not m:
        print("⚠ 在正式系統設定檔裡找不到 INFERENCE_TARGET_CLASS，請自己確認。\n" + hint)
        return
    bak = f.with_name(f"{f.name}.bak_{datetime.now():%Y%m%d_%H%M%S}")
    shutil.copy2(f, bak)
    f.write_bytes((t[:m.start()] + 'INFERENCE_TARGET_CLASS = "plate"' + t[m.end():]).encode("utf-8"))
    print(f"已把正式系統設成只收盤子：{f}\n  原本的檔案備份在 {bak}\n" + hint)


def weights_dirs(cfg) -> list[Path]:
    """去哪裡找新的 best.pt：config 的 weights_dir（Colab 存權重的 Drive 資料夾），
    沒設定就用 drive_dir 旁邊的 weights；再加上電腦的「下載」資料夾。"""
    ds = []
    w = cfg.get("weights_dir")
    if not w and cfg.get("drive_dir"):
        w = str(Path(cfg["drive_dir"]).parent / "weights")
    if w:
        ds.append(Path(w))
    ds.append(Path.home() / "Downloads")
    return [d for d in ds if d.exists()]


def find_latest(cfg) -> Path | None:
    cands = []
    for d in weights_dirs(cfg):
        it = d.rglob("best.pt") if d.name != "Downloads" else d.glob("best*.pt")
        cands += [p for p in it if p.is_file()]
    # 品項模型的訓練資料夾（xxx_dish/weights/）裡也叫 best.pt，而且比較新：要看模型種類，不能只看時間
    for p in sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True):
        if model_task(p) == "segment":
            return p
    return None


def model_task(p: Path) -> str:
    """segment＝盤子＋菜的分割模型；classify＝品項模型；讀不出來回傳空字串。"""
    from ultralytics import YOLO
    try:
        return str(YOLO(str(p)).task)
    except Exception as e:
        print(f"⚠ 讀不出這個模型，跳過：{p}（{e}）")
        return ""


def file_hash(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log_path(cfg) -> Path:
    return Path(cfg["models_dir"]) / "promote_log.json"


def read_log(cfg) -> dict:
    try:
        return json.loads(log_path(cfg).read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_log(cfg, key, entry):
    log = read_log(cfg)
    log[key] = entry
    log_path(cfg).write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")


def promote_dish(cfg, new: Path):
    """同一次訓練有品項模型（dish_best.pt）就換上，和盤子模型有沒有換無關；沒有就沿用舊的。"""
    src = new.parent / "dish_best.pt"
    md = Path(cfg["models_dir"])
    cur = md / "current_dish.pt"
    if not src.exists():
        print("這次訓練沒有品項模型（菜的張數還不夠），" + ("沿用目前的品項模型。" if cur.exists() else "品項先用圖庫比對。"))
        return
    if cur.exists() and file_hash(cur) == file_hash(src):
        print("品項模型已經是這一版，不用換。")
    else:
        if cur.exists():
            hist = md / "history"
            hist.mkdir(parents=True, exist_ok=True)
            n = len(list(hist.glob("v*_dish_*.pt"))) + 1
            shutil.move(str(cur), hist / f"v{n:03d}_dish_{datetime.now():%Y%m%d}.pt")
        shutil.copy2(src, cur)
        if (new.parent / "menu.yaml").exists():
            shutil.copy2(new.parent / "menu.yaml", md / "current_dish_menu.yaml")
        print(f"已換上品項模型：{cur}")
    install_production_dish(cfg, cur)


def install_production_dish(cfg, model_path: Path):
    """把品項模型轉成 ONNX、連同菜單放進正式系統的 models/（那邊用 OpenCV 執行，不用裝 PyTorch）。
    config.yaml 的 production_constants 留空 = 不自動放。"""
    import os
    import tempfile

    import yaml
    from ultralytics import YOLO
    p = cfg.get("production_constants", PROD_DEFAULT)
    if not p or not Path(p).exists():
        print("⚠ 找不到正式系統，品項模型沒有放過去。")
        return
    out = Path(p).resolve().parents[1] / "models"
    menu_yaml = Path(cfg["models_dir"]) / "current_dish_menu.yaml"
    names = (yaml.safe_load(menu_yaml.read_text(encoding="utf-8")) or {}).get("dishes", {}) if menu_yaml.exists() else {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "dish.pt"
        shutil.copy2(model_path, tmp)
        m = YOLO(str(tmp))
        ids = [str(m.names[k]) for k in sorted(m.names)]
        onnx = Path(m.export(format="onnx", imgsz=224, opset=12, simplify=False, verbose=False))
        out.mkdir(parents=True, exist_ok=True)
        # 先寫暫存檔再換名字，正式系統不會讀到寫一半的檔
        shutil.copy2(onnx, out / "dish.onnx.tmp")
        (out / "dish_menu.json.tmp").write_text(json.dumps(
            {"source_sha1": file_hash(model_path), "classes": ids, "dishes": {k: names.get(k, k) for k in ids}},
            ensure_ascii=False, indent=1), encoding="utf-8")
        for f in ("dish.onnx", "dish_menu.json"):
            os.replace(out / f"{f}.tmp", out / f)
    print(f"已把品項模型放進正式系統：{out}（{len(ids)} 道菜，重新啟動 plate_detect 後生效）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new_model", nargs="?", help="不填 = 自動抓最新的 best.pt")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dataset")
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cur = Path(cfg["model"])
    if args.new_model:
        new = Path(args.new_model)
    else:
        new = find_latest(cfg)
        if not new:
            print("找不到任何 best.pt。找過：" + "、".join(str(d) for d in weights_dirs(cfg)))
            print("請確認 Colab 訓練完成、Google Drive 已經同步，或用「自己選檔案」。")
            return
        print(f"最新的模型：{new}\n  （{datetime.fromtimestamp(new.stat().st_mtime):%Y-%m-%d %H:%M}）")
    if not new.exists():
        print(f"找不到：{new}")
        return
    task = model_task(new)
    if task != "segment":
        print("這不是盤子的分割模型" + ("，是品項模型。請改選同一次訓練、沒有 _dish 的資料夾裡的 best.pt，品項模型會一起換。"
                                if task == "classify" else "，不能換。"))
        return
    key = file_hash(new)
    if cur.exists() and file_hash(cur) == key:
        print("這個就是目前使用中的模型，不用換。")
        promote_dish(cfg, new)
        return
    prev = read_log(cfg).get(key)
    if prev and prev.get("result") == "rejected" and not args.force:
        print(f"這個模型 {prev['time']} 比較過了，沒有比較好，所以沒換。"
              "\n確定要換請用「自己選檔案」加 --force，或等下一次訓練。")
        promote_dish(cfg, new)
        return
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
            write_log(cfg, key, {"file": str(new), "time": f"{datetime.now():%Y-%m-%d %H:%M}",
                                 "result": "rejected", "old": a, "new": b})
            promote_dish(cfg, new)
            return

    hist = Path(cfg["models_dir"]) / "history"
    hist.mkdir(parents=True, exist_ok=True)
    if cur.exists():
        n = len(list(hist.glob("v*_*.pt"))) + 1
        backup = hist / f"v{n:03d}_{datetime.now():%Y%m%d}.pt"
        shutil.move(str(cur), backup)
        print(f"舊模型備份：{backup}")
    shutil.copy2(new, cur)
    print(f"已換上新模型：{cur}\n  來源：{new}")
    promote_dish(cfg, new)
    write_log(cfg, key, {"file": str(new), "time": f"{datetime.now():%Y-%m-%d %H:%M}", "result": "promoted"})
    guard_production(cfg, cur)


if __name__ == "__main__":
    main()
