"""建資料集：原始人工標註（COCO）+ 邊錄邊標收集的新資料 → YOLO-seg zip，全部在本機完成。

資料來源
  1. base_coco（Roboflow 匯出的 COCO，含 RLE）：保留原本 train / valid / test 切分
     → valid 是「固定驗證集」，永遠不加入自動標註
  2. work/sessions/*：
       confident/  高信心自動標註（config include_confident: true 才收）
       review/     只收「勾了 reviewed、沒勾 discard、沒有殘留 _check 框」的
     → 一律放進 train
  品項（dish/）：在品項頁確認過菜名、沒丟棄的盤子都收，不用等標註審查

盤子遮罩 = 同一組（group_id）的 plate 多邊形 − 同組的 food 多邊形（盤子不包含菜）
YOLO 一個物件只能一條多邊形：洞 / 碎塊用零寬度細縫接起來，並畫回遮罩逐一檢查。

用法：
    python pipeline/build_dataset.py                 # 用 config 的設定
    python pipeline/build_dataset.py --no-sessions   # 只轉原始 COCO
輸出：data/releases/dataset_vNNN.zip（有設 drive_dir 會再複製一份到那個 Google Drive 資料夾）
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

import dish as DSH
from common import class_roles, enabled_classes, labelme_instances, load_config, read_json
from maskutil import coco_seg_to_mask, iou, mask_to_polygon, polygon_to_mask

SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}
MIN_ROUNDTRIP_IOU = 0.97
BURST_GAP = 60        # 同一道菜隔超過 60 格（30 fps 約 2 秒）沒出現，就當成下一波


class Writer:
    def __init__(self, zf: zipfile.ZipFile, classes: dict, hull_thr: float, roles: dict):
        self.zf, self.classes, self.hull_thr, self.roles = zf, classes, hull_thr, roles
        self.stats, self.rt, self.warns = Counter(), [], []
        self.names = set()
        self.per_session = Counter()      # (錄影名稱, 類型) → 收進來的張數
        self.session_skip = Counter()     # (錄影名稱, 原因) → 沒收的張數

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
        """instances: [(類別, 主遮罩 or None, [(菜類別, 菜遮罩)...])]"""
        if name in self.names:
            name = f"{source}_{name}"
        self.names.add(name)
        self.zf.writestr(f"images/{split}/{name}", img_bytes)
        lines = []
        for k, (lab, pm, foods) in enumerate(instances):
            ref = f"{split}/{name}#{k}"
            if pm is not None and lab in self.classes and pm.any():
                ln = self._line(self.classes[lab], pm, ref)
                if ln:
                    lines.append(ln)
                    if self.roles.get(lab) == "plate":
                        self.stats[f"{split}_plate_{'with_food' if (foods or self._has_food(pm)) else 'empty_plate'}"] += 1
                    if lab != "plate":
                        self.stats[f"{split}_{lab}"] += 1
            for flab, fm in foods:
                if flab not in self.classes:
                    continue
                ln = self._line(self.classes[flab], fm, ref + "f")
                if ln:
                    lines.append(ln)
                    self.stats[f"{split}_{flab}"] += 1
        self.zf.writestr(f"labels/{split}/{Path(name).stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
        self.stats[f"{split}_images"] += 1
        self.stats[f"{split}_images_from_{source}"] += 1
        if not lines:
            self.stats[f"{split}_background"] += 1


class DishCollector:
    """品項訓練資料：每盤「人確認過品項」的菜切下來（盤子塗灰）→ dish/{train,val}/{菜單代號}/xxx.jpg
    切分：原本 COCO 照原本（val、test → val）；錄影看 _split。"""

    def __init__(self, cfg, roles):
        self.menu = DSH.load_menu(cfg)
        self.ids = {d["id"] for d in self.menu["dishes"]}
        self.roles = roles
        self.min_sharp = float(cfg.get("dish_min_sharpness", 0) or 0)
        self.min_n = int(cfg.get("dish_min_images", 30))
        self.max_n = int(cfg.get("dish_max_images", 400))
        self.items: list[dict] = []
        self.skip = Counter()
        self.mode = ""

    def add(self, d: dict, img_bytes: bytes, session: str, name: str, split: str | None = None):
        if not self.ids:
            return
        targets = []
        gs = DSH.groups_of(d, self.roles)
        for gid, g in gs.items():
            dsh, _ = DSH.group_dish(g)
            if dsh in self.ids:
                targets.append((gid, g, dsh))
            elif dsh == DSH.NONE:
                self.skip["不是菜"] += 1
        if not targets:
            return
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        h, w = d["imageHeight"], d["imageWidth"]
        if img is None:
            return
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        for gid, g, dsh in targets:
            _, fm = DSH.group_masks(g, h, w, gs)
            r = DSH.food_crop(img, fm)
            if r is None:
                self.skip["菜太小或被擋住"] += 1
                continue
            crop, _, sharp = r
            if sharp < self.min_sharp:
                self.skip["太糊"] += 1
                continue
            self.items.append({"dish": dsh, "split": split, "session": session, "order": name,
                               "name": (f"{Path(name).stem}_{gid}.jpg" if Path(name).stem.startswith(session)
                                        else f"{session}_{Path(name).stem}_{gid}.jpg"),
                               "jpg": cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()})

    def _split(self):
        """每段錄影、每道菜各自切：前面約 80% 訓練、最後約 20% 驗證。
        同一盤會連拍很多張，所以只在兩波之間（隔超過 BURST_GAP 格）切，同一波不拆開；只有一波就全部給訓練。"""
        self.mode = "每段錄影每道菜的最後約 20% 當驗證，分數可能偏樂觀"
        by = defaultdict(list)
        for it in self.items:
            if it["split"] is None:
                by[(it["session"], it["dish"])].append(it)
        for its in by.values():
            its.sort(key=lambda it: it["order"])
            cuts = [k for k in range(1, len(its)) if self._new_burst(its[k - 1]["order"], its[k]["order"])]
            cut = min(cuts, key=lambda k: abs(k - 0.8 * len(its)), default=len(its))
            if cut < 0.5 * len(its):        # 後面那一波太大：寧可沒有驗證，也不要讓訓練圖變少
                cut = len(its)
            for k, it in enumerate(its):
                it["split"] = "train" if k < cut else "val"

    @staticmethod
    def _new_burst(a: str, b: str) -> bool:
        """檔名是「場次_影格編號」就看隔幾格；沒有影格編號（匯入的圖）就當成各自獨立的圖。"""
        ma, mb = (re.search(r"_(\d{7})$", Path(x).stem) for x in (a, b))
        return int(mb[1]) - int(ma[1]) > BURST_GAP if ma and mb else a != b

    def write(self, zf) -> dict:
        if not self.items:
            return {}
        self._split()
        names = {d["id"]: d["name"] for d in self.menu["dishes"]}
        by = defaultdict(list)
        for it in self.items:
            by[(it["dish"], it["split"])].append(it)
        stats = {}
        import hashlib
        for dsh in sorted({k[0] for k in by}):
            tr = by.get((dsh, "train"), [])
            va = by.get((dsh, "val"), []) if tr else []
            out = {}
            for sp, its, cap in (("train", tr, self.max_n), ("val", va, max(10, self.max_n // 4))):
                its = sorted(its, key=lambda it: hashlib.md5(it["name"].encode()).hexdigest())[:cap]
                for it in its:
                    zf.writestr(f"dish/{sp}/{dsh}/{it['name']}", it["jpg"])
                out[sp] = len(its)
            stats[dsh] = {"name": names.get(dsh, dsh), **out}
        zf.writestr("menu.yaml", yaml.safe_dump({"dishes": {k: names[k] for k in sorted(stats)},
                                                 "min_images": self.min_n}, allow_unicode=True, sort_keys=False))
        return stats

    def summary(self, stats: dict) -> list[str]:
        if not stats:
            return ["品項：還沒有確認過品項的盤子（到「審查標註 → 品項」替菜取名字）"]
        enough = [s for s in stats.values() if s.get("train", 0) >= self.min_n]
        L = [f"品項：{len(stats)} 道菜（{self.mode}）；夠訓練的（train 至少 {self.min_n} 張）{len(enough)} 道"]
        for k, s in sorted(stats.items(), key=lambda kv: -kv[1].get("train", 0)):
            L.append(f"  {s['name']}：train {s.get('train', 0)} ／ val {s.get('val', 0)}"
                     + ("" if s.get("train", 0) >= self.min_n else f"　⚠ 還差 {self.min_n - s.get('train', 0)} 張"))
        if self.skip:
            L.append("  沒收進品項的：" + "、".join(f"{k} {v}" for k, v in self.skip.items()))
        if len(enough) < 2:
            L.append("  （少於 2 道菜夠張數：Colab 這次不訓練品項模型，先用圖庫比對）")
        return L


def count_unchecked(wr: Writer, split: str, d: dict):
    """自動推算、還沒人確認過的菜（摘要用）"""
    wr.stats[f"{split}_food_unchecked"] += sum(1 for s in d.get("shapes", [])
                                               if s.get("flags", {}).get("auto_food") and not s["flags"].get("checked"))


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
                inst.append(("plate", coco_seg_to_mask(a["segmentation"], h, w), []))
            wr.add(split, im["file_name"], src.read(f"{base}/{im['file_name']}"), inst, "coco")


def coco_session(cfg) -> Path | None:
    """升級「加入菜」後，原本的 COCO 會變成 sessions/coco（可以在標註工具裡修改），以它為準。"""
    d = Path(cfg["sessions_dir"]) / "coco"
    try:
        return d if read_json(d / "session.json").get("kind") == "coco" else None
    except Exception:
        return None


def add_coco_session(wr: Writer, sdir: Path, dc: DishCollector | None = None):
    """sessions/coco/{train,val,test}：照原本的切分放回去（val／test 永遠不混進新資料）。"""
    for split in ("train", "val", "test"):
        for jp in sorted((sdir / split).glob("*.json")):
            d = read_json(jp)
            if d.get("flags", {}).get("discard"):
                wr.stats["coco_discard"] += 1
                continue
            ip = jp.with_suffix(".jpg")
            if not ip.exists():
                continue
            h, w = d["imageHeight"], d["imageWidth"]
            name = d.get("meta", {}).get("original_file") or ip.name
            count_unchecked(wr, split, d)
            b = ip.read_bytes()
            wr.add(split, name, b, labelme_instances(d, h, w, wr.roles), "coco")
            if dc:
                dc.add(d, b, "coco", ip.stem, "train" if split == "train" else "val")


def _usable(sdir: Path) -> int:
    n = 0
    for jp in sdir.glob("*/*.json"):
        try:
            f = read_json(jp).get("flags", {})
        except Exception:
            continue
        n += (not f.get("discard")) and (jp.parent.name != "review" or bool(f.get("reviewed")))
    return n


def pick_sessions(root: Path, wr: Writer) -> list[Path]:
    """同一段影片切了兩次（例如 xxx 和 xxx_2）只收一批：收能用的圖比較多的那批，其他的跳過，避免資料重複。"""
    dirs = [d for d in sorted(root.glob("*")) if d.is_dir() and d.name != "coco"]
    by_src: dict[str, list[Path]] = defaultdict(list)
    for d in dirs:
        try:
            src = str(read_json(d / "session.json").get("source", ""))
        except Exception:
            src = ""
        key = Path(src).resolve().as_posix().lower() if src.lower().endswith((".mp4", ".avi", ".mov", ".mkv")) else d.name
        by_src[key].append(d)
    keep = set()
    for group in by_src.values():
        best = max(group, key=_usable)
        keep.add(best)
        for d in group:
            if d is not best:
                wr.session_skip[(d.name, f"和 {best.name} 是同一段影片，整批不收")] += _usable(d)
                wr.stats["skip_duplicate_video"] += 1
    return [d for d in dirs if d in keep]


def add_sessions(wr: Writer, cfg, manifest: list, dc: DishCollector | None = None):
    for sdir in pick_sessions(Path(cfg["sessions_dir"]), wr):
        seg_buckets = ["review", "empty"] + (["confident"] if cfg.get("include_confident") else [])
        for b in ("review", "empty", "confident"):
            for jp in sorted((sdir / b).glob("*.json")):
                d = read_json(jp)
                flags = d.get("flags", {})
                if flags.get("discard"):
                    if b in seg_buckets:
                        wr.stats["skip_discard"] += 1
                        wr.session_skip[(sdir.name, "丟棄")] += 1
                    continue
                ip = jp.with_suffix(".jpg")
                raw = None
                # 品項：在品項頁確認過菜名就收，不用等標註審查（你在品項頁已經看過這盤菜了）
                if dc and ip.exists():
                    raw = ip.read_bytes()
                    dc.add(d, raw, sdir.name, ip.name)
                if b not in seg_buckets:
                    continue
                # 盤子／菜的形狀：要審過才收（形狀錯了會教壞模型）
                if b == "review" and not flags.get("reviewed"):
                    wr.stats["skip_pending_review"] += 1
                    wr.session_skip[(sdir.name, "還沒審")] += 1
                    continue
                if any(s["label"] == "_check" for s in d.get("shapes", [])):
                    wr.stats["skip_has_check_box"] += 1
                    wr.session_skip[(sdir.name, "還有紅色?框")] += 1
                    continue
                if not ip.exists():
                    continue
                h, w = d["imageHeight"], d["imageWidth"]
                count_unchecked(wr, "train", d)
                raw = raw if raw is not None else ip.read_bytes()
                wr.add("train", ip.name, raw, labelme_instances(d, h, w, wr.roles), f"session_{b}")
                manifest.append(str(jp))
                wr.per_session[(sdir.name, b)] += 1


BUCKET_NAME = {"review": "審查確認", "confident": "高信心", "empty": "空畫面"}


def make_summary(name: str, c: Counter, wr: Writer, prev: tuple[str, dict] | None) -> str:
    """給人看的摘要：這一版總共幾張、原本 COCO 幾張、新資料幾張（每段錄影各幾張）、比上一版多幾張。"""
    g = lambda k: c.get(k, 0)
    new = sum(wr.per_session.values())
    coco_tr, coco_va, coco_te = g("train_images_from_coco"), g("val_images_from_coco"), g("test_images_from_coco")
    L = [f"===== {name}（{datetime.now():%Y-%m-%d %H:%M}）=====",
         f"訓練用總數：train {g('train_images')} 張 ／ val {g('val_images')} 張 ／ test {g('test_images')} 張"
         f"（合計 {g('train_images') + g('val_images') + g('test_images')} 張）",
         f"  ├ 原本 COCO：train {coco_tr} ／ val {coco_va} ／ test {coco_te}（共 {coco_tr + coco_va + coco_te} 張）",
         f"  └ 新資料（全部放進 train）：{new} 張"
         f"（審查確認 {g('train_images_from_session_review')}、高信心 {g('train_images_from_session_confident')}、"
         f"空畫面 {g('train_images_from_session_empty')}）"]
    sess = sorted({k[0] for k in wr.per_session} | {k[0] for k in wr.session_skip})
    if sess:
        L.append("每段錄影：")
        for sn in sess:
            got = sum(v for (a, _), v in wr.per_session.items() if a == sn)
            parts = "、".join(f"{BUCKET_NAME[b]} {wr.per_session[(sn, b)]}" for b in ("review", "confident", "empty")
                             if wr.per_session[(sn, b)])
            skip = "、".join(f"{r} {v}" for (a, r), v in sorted(wr.session_skip.items()) if a == sn)
            L.append(f"  {sn}：收 {got} 張（{parts or '無'}）" + (f"；沒收：{skip}" if skip else ""))
    if prev:
        pn, pc = prev
        pnew = sum(v for k, v in pc.items() if k.startswith("train_images_from_session"))
        L.append(f"和上一版 {pn} 比：train {g('train_images') - pc.get('train_images', 0):+d} 張"
                 f"（新資料 {pnew} → {new}）")
    tr_e, tr_f = g("train_plate_empty_plate"), g("train_plate_with_food")
    L.append(f"train 裡的盤子：{tr_e + tr_f} 個（空盤 {tr_e}、有菜 {tr_f}）")
    if "food" in wr.classes:
        fd = [g(f"{sp}_food") for sp in ("train", "val", "test")]
        un = [g(f"{sp}_food_unchecked") for sp in ("train", "val", "test")]
        L.append(f"菜：train {fd[0]} ／ val {fd[1]} ／ test {fd[2]} 塊"
                 + (f"（自動推算、還沒人確認的：train {un[0]} ／ val {un[1]} ／ test {un[2]}）" if sum(un) else ""))
        if un[1] + un[2]:
            L.append("⚠ val／test 還有沒確認的菜，「菜」的評分分數僅供參考（到「審查標註 → 更多 → 檢查推算的菜」確認）")
    if g("skip_pending_review"):
        L.append(f"⚠ 還有 {g('skip_pending_review')} 張待審沒確認，這次沒收進來")
    return "\n".join(L)


def drive_to_colab(p: Path) -> str | None:
    """G:/我的雲端硬碟/xxx → /content/drive/MyDrive/xxx（Google Drive 電腦版的路徑換成 Colab 的路徑）"""
    parts = p.as_posix().split("/")
    for k, seg in enumerate(parts):
        if seg in ("我的雲端硬碟", "My Drive"):
            return "/content/drive/MyDrive/" + "/".join(parts[k + 1:])
    return None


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
    olds = sorted((int(m.group(1)), q) for q in out_dir.glob("dataset_v*.zip")
                  if (m := re.fullmatch(r"dataset_v(\d+)\.zip", q.name)))
    version = (olds[-1][0] if olds else 0) + 1          # 用最大的版本號 +1（刪掉舊版也不會撞名）
    out_zip = out_dir / f"dataset_v{version:03d}.zip"
    prev = None
    for _, q in reversed(olds):
        try:
            prev = (q.stem, json.loads(zipfile.ZipFile(q).read("build_report.json"))["counts"])
            break
        except Exception:
            continue
    manifest: list[str] = []

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        wr = Writer(zf, classes, cfg["food_hull_ratio"], class_roles(cfg))
        dc = DishCollector(cfg, class_roles(cfg))
        cs = None if args.coco else coco_session(cfg)
        if cs:
            print("原本的 COCO：使用", cs)
            add_coco_session(wr, cs, dc)
        else:
            add_coco(wr, args.coco or cfg["base_coco"])
        if not args.no_sessions:
            add_sessions(wr, cfg, manifest, dc)
        dish_stats = dc.write(zf)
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
        summary = make_summary(out_zip.stem, wr.stats, wr, prev)
        if dc.ids:
            summary += "\n" + "\n".join(dc.summary(dish_stats))
        report["dish"] = dish_stats
        report["summary"] = summary
        report["per_session"] = {f"{a}/{b}": v for (a, b), v in sorted(wr.per_session.items())}
        zf.writestr("build_report.json", json.dumps(report, ensure_ascii=False, indent=2))
        zf.writestr("資料集說明.txt", summary + "\n")

    c = wr.stats
    tr_e, tr_f = c["train_plate_empty_plate"], c["train_plate_with_food"]
    hist = out_dir / "資料集紀錄.txt"                     # 每一版的摘要都累積在這裡（最新的在最上面）
    old = hist.read_text(encoding="utf-8") if hist.exists() else ""
    hist.write_text(summary + "\n\n" + old, encoding="utf-8")
    print(f"\n多邊形轉換檢查：平均 IoU {report['roundtrip_iou']['mean']:.4f}，"
          f"低於 {MIN_ROUNDTRIP_IOU} 的有 {len(wr.warns)} 個（多為遠處極小盤子，詳見 zip 內 build_report.json）")
    tot = max(1, tr_e + tr_f)
    if min(tr_e, tr_f) / tot < 0.2:
        print("⚠ 空盤和有菜的比例很不平均，建議多錄比較少的那種情況")
    print("\n" + summary)
    print(f"\n輸出：{out_zip}")
    print(f"所有版本的紀錄：{hist}")
    if cfg.get("drive_dir"):
        dd = Path(cfg["drive_dir"])
        dd.mkdir(parents=True, exist_ok=True)
        print("複製到 Google Drive 中…")
        shutil.copy2(out_zip, dd / out_zip.name)
        shutil.copy2(hist, dd / hist.name)
        print(f"已複製到 Google Drive：{dd / out_zip.name}")
        colab = drive_to_colab(dd / out_zip.name)
        if colab:
            print(f"\nColab 路徑：{colab}\n（notebook 的 DATA_SOURCE 保持 'latest' 就會自動用這個最新版本）")
        print("（Google Drive 上傳需要一點時間，右下角雲端圖示同步完成後再到 Colab 執行）")


if __name__ == "__main__":
    main()
