"""匯入標記。資料夾裡有「匯出資訊」就是 A，沒有就是 B：

A. 匯出後改過的標記放回原本的標註檔：只更新匯出的那幾盤；寫入前先備份；
   匯出後原檔也被改過的（衝突）預設不動。
B. 外面標好的圖加進來：LabelMe（圖＋同名 json）、COCO（json）、YOLO 分割（txt）→ 變成一個新的場次。

用法：
    python pipeline/import_labels.py scan  資料夾              # 只檢查，不寫入
    python pipeline/import_labels.py apply 資料夾 [--overwrite]                       # A
    python pipeline/import_labels.py apply 資料夾 --map '{"salmon":"dish:鮭魚"}' [--reviewed]   # B
      --map 每個類別：plate（盤子）、food（菜）、dish:菜名（框的是這道菜）、skip（不要）
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

import dish as DSH
from common import box_iou, class_list, class_roles, load_config, plate_geometry, read_json, write_json
from maskutil import coco_seg_to_mask

MANIFEST = "匯出資訊.json"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DESC = "匯入的標記"


# ---------------- 共用 ----------------
def norm(s: dict) -> str:
    """形狀的比對用字串：類別、群組、座標（小數一位）"""
    return json.dumps([s.get("label"), s.get("group_id"), np.round(np.asarray(s["points"], float), 1).tolist()])


def geo(s: dict) -> str:
    return json.dumps([s.get("label"), np.round(np.asarray(to_polygon(s) or s.get("points") or [], float), 1).tolist()])


def already(edited: list[dict], orig: list[dict], cur: list[dict]) -> bool:
    """改的內容原檔裡已經有了（匯入過）"""
    e, o, c = (Counter(geo(s) for s in x) for x in (edited, orig, cur))
    return e <= c and not (o - e) & c


def to_polygon(s: dict):
    """→ 多邊形的點；長方形轉成四個角；其他形狀（圓、線、點）回傳 None"""
    p, t = s.get("points") or [], s.get("shape_type") or "polygon"
    if t == "rectangle" and len(p) == 2:
        (x0, y0), (x1, y1) = p
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return p if t in ("polygon", "rectangle") and len(p) >= 3 else None


def bbox(shapes) -> list[float]:
    p = np.concatenate([np.asarray(s["points"], float).reshape(-1, 2) for s in shapes])
    return [*p.min(0), *p.max(0)]


def guess_class(name: str, cfg, menu: dict) -> str:
    n = str(name).strip()
    for c in class_list(cfg):
        if n.lower() in (str(c["key"]).lower(), str(c["name"]).lower()):
            return c["role"] if c["role"] in ("plate", "food") else "skip"
    if n.lower() in ("plate", "plates", "盤", "盤子"):
        return "plate"
    if n.lower() in ("food", "foods", "菜", "食物"):
        return "food"
    return f"dish:{n}" if n in {d["name"] for d in menu["dishes"]} else "skip"


def attach_food(shapes: list[dict], h: int, w: int) -> int:
    """group_id 是 None 的菜：放到它所在的那個盤子（至少一半在盤子範圍裡）。回傳找不到盤子的塊數。"""
    loose = [s for s in shapes if s["label"] == "food" and s.get("group_id") is None]
    if not loose:
        return 0
    plates = defaultdict(list)
    for s in shapes:
        if s["label"] == "plate":
            plates[s["group_id"]].append(np.asarray(s["points"], float).round().astype(np.int32))
    hulls = {}
    for g, ps in plates.items():
        hulls[g] = np.zeros((h, w), np.uint8)
        cv2.fillPoly(hulls[g], [cv2.convexHull(np.concatenate(ps))], 1)
    lost = 0
    for s in loose:
        m = DSH._fill([s], h, w)
        best = max(hulls, key=lambda g: int((hulls[g] & m).sum()), default=None)
        if best is not None and (hulls[best] & m).sum() >= 0.5 * max(1, m.sum()):
            s["group_id"] = best
        else:
            lost += 1
    return lost


def safe_write(p: Path, d: dict):
    t = p.with_name(p.name + ".tmp")
    write_json(t, d)
    os.replace(t, p)


# ---------------- A：放回原本的標註 ----------------
def merge_back(edited: dict, orig: list[dict], cur: dict, cfg, menu) -> tuple[list[dict], list[dict], Counter]:
    """edited：改過的標記檔；orig：匯出當下的形狀；cur：原本的標註檔（現在）→ (新的 shapes, 其中屬於這次匯入的, 統計)"""
    st = Counter()
    h, w = cur["imageHeight"], cur["imageWidth"]
    o_norm = {norm(s) for s in orig}
    gids = {s.get("group_id") for s in orig if s.get("group_id") is not None}
    mine = [s for s in cur["shapes"] if s.get("group_id") in gids or norm(s) in o_norm]
    keep = [s for s in cur["shapes"] if not any(s is m for m in mine)]
    pool = {norm(s): s for s in mine}
    out, fresh = [], []
    for s in edited["shapes"]:
        k = norm(s) if s.get("points") else ""
        if k in pool:                                   # 沒動過的：原封不動沿用
            out.append(pool[k])
            continue
        lab = s.get("label")
        if lab not in ("plate", "food"):
            lab = guess_class(lab, cfg, menu)
            lab = "food" if lab.startswith("dish:") else lab
        pts = to_polygon(s)
        if lab == "skip" or pts is None:
            st["略過的形狀"] += 1
            continue
        fresh.append({"label": lab, "points": pts, "group_id": s.get("group_id"), "shape_type": "polygon",
                      "flags": {}, "description": DESC})
    # 群組號碼：整個盤子重畫、沒有號碼的，位置差不多就接回原本那盤（菜名才不會掉）
    have = {s.get("group_id") for s in out + fresh if s["label"] == "plate"}
    lost = {g: bbox([s for s in mine if s.get("group_id") == g and s["label"] == "plate"]) for g in gids - have
            if any(s.get("group_id") == g and s["label"] == "plate" for s in mine)}
    nxt = max([s["group_id"] for s in cur["shapes"] + fresh if isinstance(s.get("group_id"), int)] or [0])
    remap = {}
    for s in [f for f in fresh if f["label"] == "plate"] + [f for f in fresh if f["label"] == "food"]:
        g = s["group_id"]
        if g in gids:
            continue
        if g is not None and g in remap:
            s["group_id"] = remap[g]
            continue
        if s["label"] == "food":
            s["group_id"] = None
            continue
        b = bbox([s])
        best = max(lost, key=lambda x: box_iou(b, lost[x]), default=None)
        if best is not None and box_iou(b, lost[best]) >= 0.5:
            new = best
            lost.pop(best)
        else:
            nxt += 1
            new = nxt
        s["group_id"] = new
        if g is not None:
            remap[g] = new
    out += fresh
    st["找不到盤子的菜"] += attach_food(out, h, w)
    foods = {s.get("group_id") for s in out if s["label"] == "food"}
    for s in fresh:
        if s["label"] == "plate":
            for o in mine:
                if o["label"] == "plate" and o.get("group_id") == s["group_id"]:
                    s["flags"] = copy.deepcopy(o.get("flags") or {})
                    break
            if s["group_id"] in foods:
                s["flags"]["has_food"] = True
            s["flags"].setdefault("has_food", False)
    return keep + out, out, st


def conflicted(orig: list[dict], cur: dict) -> bool:
    """匯出之後，原檔裡的這幾盤有沒有又被改過（菜名改了不算，會保留新的菜名）"""
    gids = {s.get("group_id") for s in orig if s.get("group_id") is not None}
    now, old = {norm(s) for s in cur["shapes"]}, {norm(s) for s in orig}
    return not old <= now or any(s.get("group_id") in gids and norm(s) not in old for s in cur["shapes"])


def plan_back(folder: Path, cfg) -> dict:
    man = read_json(folder / MANIFEST)["files"]
    root = Path(cfg["sessions_dir"])
    p = {"kind": "back", "change": [], "conflict": [], "same": 0, "problem": [], "total": len(man)}
    for name, m in man.items():
        jp, src = folder / f"{name}.json", root / m["src"]
        if root.resolve() not in src.resolve().parents or not src.exists():
            p["problem"].append(f"{name}：找不到原本的標註檔")
            continue
        if not jp.exists():
            p["problem"].append(f"{name}：標記檔（json）不見了")
            continue
        try:
            d, cur = read_json(jp), read_json(src)
            if (Counter(norm(s) for s in d["shapes"]) == Counter(norm(s) for s in m["orig"])
                    or already(d["shapes"], m["orig"], cur["shapes"])):
                p["same"] += 1
                continue
            im = folder / f"{name}.jpg"
            if im.exists() and im.read_bytes() != src.with_suffix(".jpg").read_bytes():
                p["problem"].append(f"{name}：圖片被改過（大小或內容），標記的位置可能對不上")
                continue
        except Exception as e:  # noqa: BLE001
            p["problem"].append(f"{name}：讀不到（{e}）")
            continue
        p["conflict" if conflicted(m["orig"], cur) else "change"].append(name)
    p["extra"] = sum(1 for f in folder.glob("*.json") if f.name != MANIFEST and f.stem not in man)
    return p


def apply_back(folder: Path, cfg, overwrite: bool) -> str:
    p = plan_back(folder, cfg)
    mf = read_json(folder / MANIFEST)
    man, root, menu = mf["files"], Path(cfg["sessions_dir"]), DSH.load_menu(cfg)
    todo = p["change"] + (p["conflict"] if overwrite else [])
    st, new = Counter(), {}
    for name in todo:                                   # 全部先算好，都沒出錯才開始寫
        src = root / man[name]["src"]
        cur = read_json(src)
        cur["shapes"], mine, s = merge_back(read_json(folder / f"{name}.json"), man[name]["orig"], cur, cfg, menu)
        st.update(s)
        new[src] = (cur, name, mine)
    lines = []
    if new:
        bk = root.parent / "backups" / f"標註檔備份_匯入前_{datetime.now():%Y%m%d_%H%M%S}.zip"
        bk.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bk, "w", zipfile.ZIP_DEFLATED) as z:
            for src in new:
                z.write(src, src.relative_to(root).as_posix())
        for src, (d, name, mine) in new.items():
            safe_write(src, d)
            man[name]["orig"] = mine                    # 之後再改、再匯入時，拿這次的結果來比
        safe_write(folder / MANIFEST, mf)
        lines += [f"更新了 {len(new)} 張圖的標記。", f"更新前的標註備份在：{bk}"]
    else:
        lines.append("沒有需要更新的標記。")
    if p["conflict"] and not overwrite:
        lines.append(f"有 {len(p['conflict'])} 張匯出後在標註工具又改過，沒有動。")
    if p["problem"]:
        lines.append(f"有 {len(p['problem'])} 張有問題，略過。")
    lines += [f"{k}：{n} 個。" for k, n in st.items() if n]
    return "\n".join(lines)


# ---------------- B：外面的圖和標記 ----------------
def _img_index(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


def read_foreign(folder: Path) -> tuple[list[dict], Counter]:
    """→ [{img, kind, items: [{cls, group, dish, pts | seg | yolo}]}]"""
    imgs, st = _img_index(folder), Counter()
    recs: dict[Path, dict] = {}
    coco = []
    for jp in sorted(folder.rglob("*.json")):
        if jp.name == MANIFEST:
            continue
        try:
            d = read_json(jp)
        except Exception:
            st["讀不到的 json"] += 1
            continue
        if not isinstance(d, dict):
            continue
        if {"images", "annotations", "categories"} <= d.keys():
            coco.append((jp, d))
        elif isinstance(d.get("shapes"), list):
            im = next((q for e in IMG_EXT for q in (jp.with_suffix(e), jp.with_suffix(e.upper())) if q.exists()), None)
            if im is None:
                q = jp.parent / Path(str(d.get("imagePath", "")).replace("\\", "/")).name
                im = q if q.is_file() and q.suffix.lower() in IMG_EXT else None
            if im is None:
                st["標記找不到圖"] += 1
                continue
            items = []
            for s in d["shapes"]:
                pts = to_polygon(s)
                if pts is None:
                    st["不是多邊形的標記"] += 1
                    continue
                items.append({"cls": str(s.get("label")), "group": s.get("group_id"), "pts": pts,
                              "dish": (s.get("flags") or {}).get("dish_name")})
            recs[im] = {"img": im, "kind": "LabelMe", "items": items, "size": (d.get("imageHeight"), d.get("imageWidth"))}
    for jp, d in coco:
        cat = {c["id"]: str(c["name"]) for c in d["categories"]}
        anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        by_name = defaultdict(list)
        for q in imgs:
            by_name[q.name].append(q)
        for im in d["images"]:
            nm = str(im["file_name"]).replace("\\", "/")
            q = jp.parent / nm
            if not q.is_file():
                c = by_name.get(Path(nm).name, [])
                q = c[0] if len(c) == 1 else None         # 同名的有好幾張：分不出是哪一張，不猜
            if q is None:
                st["標記找不到圖"] += 1
                continue
            items = []
            for a in anns[im["id"]]:
                if not a.get("segmentation"):
                    st["只有方框的標記"] += 1
                    continue
                items.append({"cls": cat.get(a["category_id"], "?"), "group": None, "seg": a["segmentation"]})
            recs.setdefault(q, {"img": q, "kind": "COCO", "items": items, "size": (im["height"], im["width"])})
    names = {}
    for y in sorted([*folder.rglob("data.yaml"), *folder.rglob("data.yml"), *folder.rglob("dataset.yaml")]):
        try:
            n = (yaml.safe_load(y.read_text(encoding="utf-8")) or {}).get("names") or {}
        except Exception:
            continue
        names = {int(k): str(v) for k, v in (n.items() if isinstance(n, dict) else enumerate(n))}
        break
    if not names:
        for t in folder.rglob("classes.txt"):
            names = dict(enumerate(t.read_text(encoding="utf-8").split("\n")))
            break
    for q in imgs:
        if q in recs:
            continue
        parts = list(q.relative_to(folder).parts)
        cand = [q.with_suffix(".txt")]
        if "images" in parts:
            k = len(parts) - 1 - parts[::-1].index("images")
            cand.append((folder / Path(*parts[:k], "labels", *parts[k + 1:])).with_suffix(".txt"))
        t = next((c for c in cand if c.exists()), None)
        if t is None:
            st["沒有標記的圖"] += 1
            continue
        items, bad = [], False
        for ln in t.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if not v:
                continue
            try:
                c, xy = int(float(v[0])), [float(x) for x in v[1:]]
            except ValueError:
                bad = True
                break
            if len(xy) < 6 or len(xy) % 2:
                st["只有方框的標記"] += 1
                continue
            items.append({"cls": names.get(c, "").strip() or f"類別 {c}", "group": None, "yolo": xy})
        if bad:
            st["沒有標記的圖"] += 1
            continue
        recs[q] = {"img": q, "kind": "YOLO", "items": items, "size": None}
    return list(recs.values()), st


def plan_new(folder: Path, cfg) -> dict:
    recs, st = read_foreign(folder)
    menu = DSH.load_menu(cfg)
    cls = Counter(i["cls"] for r in recs for i in r["items"])
    return {"kind": "new", "images": len(recs), "formats": dict(Counter(r["kind"] for r in recs)),
            "classes": [{"name": c, "count": n, "guess": guess_class(c, cfg, menu)} for c, n in cls.most_common()],
            "notes": dict(st), "menu": [d["name"] for d in menu["dishes"]]}


def build_shapes(rec: dict, mp: dict, h: int, w: int, thr: float, has_food_cls: bool, st: Counter):
    """→ (shapes, {gid: 菜名})"""
    shapes, dishes, nxt = [], {}, 0
    used = {}
    for it in rec["items"]:
        to = mp.get(it["cls"], "skip")
        if to == "skip":
            continue
        dish = to[5:] if to.startswith("dish:") else None
        lab = "plate" if to == "plate" else "food"
        if "pts" in it:
            outers, holes, hf = [np.asarray(it["pts"], float)], [], False
        else:
            if "yolo" in it:
                m = np.zeros((h, w), np.uint8)
                cv2.fillPoly(m, [(np.asarray(it["yolo"]).reshape(-1, 2) * [w, h]).round().astype(np.int32)], 1)
            else:
                m = coco_seg_to_mask(it["seg"], h, w)
            g = plate_geometry(m, thr)
            if g is None:
                st["太小的標記"] += 1
                continue
            outers, holes, hf = g["outers"], g["holes"], g["has_food"]
        gid = None
        if lab == "plate":
            key = it["group"]
            if key is not None and key in used:
                gid = used[key]
            else:
                nxt += 1
                gid = nxt
                if key is not None:
                    used[key] = gid
        for p in outers:
            q = np.clip(np.asarray(p, float), 0, [w, h])
            shapes.append({"label": lab, "points": q.tolist(), "group_id": gid, "shape_type": "polygon",
                           "flags": {"has_food": bool(hf)} if lab == "plate" else {}, "description": DESC,
                           "_g": it["group"], "_dish": dish or it.get("dish")})
        if lab == "plate" and not has_food_cls:          # 沒有另外標菜：盤子中間的洞就是菜
            shapes += [{"label": "food", "points": np.asarray(p, float).tolist(), "group_id": gid,
                        "shape_type": "polygon", "flags": {}, "description": "盤子中間的菜（從遮罩的洞自動產生）"}
                       for p in holes]
    for s in shapes:                                      # 原本就有同組的（LabelMe）：照原本的
        if s["label"] == "food" and s["group_id"] is None and s.get("_g") in used:
            s["group_id"] = used[s["_g"]]
    st["找不到盤子的菜"] += attach_food(shapes, h, w)
    foods = {s["group_id"] for s in shapes if s["label"] == "food"}
    for s in shapes:
        s.pop("_g", None)
        dn = s.pop("_dish", None)
        if dn and s["group_id"] is not None:
            if dishes.setdefault(s["group_id"], dn) != dn:
                st["同一盤有兩種菜名（用第一個）"] += 1
        if s["label"] == "plate" and s["group_id"] in foods:
            s["flags"]["has_food"] = True
    return shapes, dishes


def apply_new(folder: Path, cfg, mp: dict, reviewed: bool) -> str:
    recs, _ = read_foreign(folder)
    if not recs:
        sys.exit("沒有找到圖和標記")
    if not any(v != "skip" for v in mp.values()):
        sys.exit("所有類別都選了「不要」，沒有東西可以匯入")
    root = Path(cfg["sessions_dir"])
    thr = cfg.get("food_hull_ratio", 0.93)
    has_food_cls = any(v == "food" or v.startswith("dish:") for v in mp.values())
    seen = {hashlib.md5(p.read_bytes()).hexdigest() for p in root.glob("*/*/*.jpg")}
    for jp in root.glob("import_*/*/*.json"):             # png 會轉成 jpg，內容不一樣了：用當時記下的原檔指紋比
        seen.add(read_json(jp).get("meta", {}).get("md5"))
    session = f"import_{datetime.now():%Y%m%d_%H%M%S}"
    while (root / session).exists():
        session += "_2"
    tmp = root.parent / f"{session}_未完成"               # 做完才搬進 sessions，中途失敗不會留下半套
    (tmp / "review").mkdir(parents=True)
    st, plates, names, menu_ids = Counter(), Counter(), set(), {}
    try:
        jobs = []
        for n, r in enumerate(recs, 1):
            if n % 200 == 0:
                print(f"匯入 {n} / {len(recs)}")
            raw = r["img"].read_bytes()
            md = hashlib.md5(raw).hexdigest()
            if md in seen:
                st["已經有的圖（略過）"] += 1
                continue
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                st["打不開的圖"] += 1
                continue
            h, w = img.shape[:2]
            if r["size"] and all(r["size"]) and tuple(r["size"]) != (h, w):
                st["圖和標記的尺寸不同（略過）"] += 1
                continue
            seen.add(md)
            shapes, dishes = build_shapes(r, mp, h, w, thr, has_food_cls, st)
            base = re.sub(r'[\\/:*?"<>|#%]', "_", r["img"].stem)
            if not base.isascii():                        # 影像程式讀不到中文檔名；原本的檔名記在 meta
                base = f"img_{n:05d}"
            stem, k = base, 2
            while stem.lower() in names:
                stem, k = f"{base}_{k}", k + 1
            names.add(stem.lower())
            ip = tmp / "review" / f"{stem}.jpg"
            if r["img"].suffix.lower() in (".jpg", ".jpeg"):
                shutil.copy2(r["img"], ip)
            else:
                ip.write_bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            jobs.append((ip.with_suffix(".json"), h, w, shapes, dishes, r, md))
        if not jobs:
            raise SystemExit("沒有新的圖可以匯入：" + "、".join(f"{k} {n}" for k, n in st.items() if n))
        with DSH.LOCK:                                     # 菜名對到菜單，沒有的加進去
            menu = DSH.load_menu(cfg)
            menu_ids = {d["name"]: d["id"] for d in menu["dishes"]}
            added = []
            for dn in dict.fromkeys(x for j in jobs for x in j[4].values()):
                if dn not in menu_ids:
                    menu_ids[dn] = DSH.new_id(menu, "d")
                    menu["dishes"].append({"id": menu_ids[dn], "name": dn})
                    added.append(dn)
        for jp, h, w, shapes, dishes, r, md in jobs:
            for s in shapes:
                if s["label"] == "plate" and s["group_id"] in dishes:
                    s["flags"].update(dish=menu_ids[dishes[s["group_id"]]], dish_by="human")
            plates.update(dishes.values())
            st["盤子"] += len({s["group_id"] for s in shapes if s["label"] == "plate"})
            st["菜"] += sum(s["label"] == "food" for s in shapes)
            write_json(jp, {"version": "5.0.0", "flags": {"reviewed": reviewed, "discard": False}, "shapes": shapes,
                            "imagePath": jp.with_suffix(".jpg").name, "imageData": None, "imageHeight": h,
                            "imageWidth": w, "meta": {"session": session, "bucket": "review", "source": "import",
                                                      "original_file": r["img"].name, "md5": md}})
        write_json(tmp / "session.json", {"kind": "import", "source": str(folder),
                                          "imported": datetime.now().isoformat(timespec="seconds"), "map": mp})
        if added:
            DSH.save_menu(cfg, menu)
        tmp.rename(root / session)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    lines = [f"匯入了 {len(jobs)} 張圖：{st.pop('盤子')} 個盤子、{st.pop('菜')} 塊菜。", f"場次名稱：{session}"]
    lines += [f"　{k}：{n} 盤" for k, n in plates.most_common()]
    if added:
        lines.append("菜單新增：" + "、".join(added))
    lines += [f"{k}：{n}" for k, n in st.items() if n]
    lines.append("已當作審查過，下次建立資料集就會用到。" if reviewed else "請到「開始審查」看過，確認後才會拿去訓練盤子模型。")
    return "\n".join(lines)


# ---------------- 入口 ----------------
def kind_of(folder: Path, cfg) -> str:
    try:
        man = read_json(folder / MANIFEST)["files"]
    except Exception:
        return "new"
    root = Path(cfg["sessions_dir"])                       # 別台電腦匯出的：這裡沒有原檔 → 當成新的圖
    return "back" if any((root / m["src"]).exists() for m in man.values()) else "new"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "apply"])
    ap.add_argument("folder")
    ap.add_argument("--config")
    ap.add_argument("--out", help="結果另外寫成檔案（主控台用）")
    ap.add_argument("--overwrite", action="store_true", help="A：衝突的也用匯入的蓋掉")
    ap.add_argument("--map", default="", help="B：類別對應（JSON）；沒給就用猜的")
    ap.add_argument("--reviewed", action="store_true", help="B：標記已經人工確認過")
    a = ap.parse_args()
    cfg, folder = load_config(a.config), Path(a.folder)
    if not folder.is_dir():
        sys.exit(f"找不到資料夾：{folder}")
    root = Path(cfg["sessions_dir"]).resolve()
    if folder.resolve() == root or root in folder.resolve().parents or folder.resolve() in root.parents:
        sys.exit("這是標註工具自己的資料夾，不能匯入自己")
    kind = kind_of(folder, cfg)
    if a.mode == "scan":
        r = plan_back(folder, cfg) if kind == "back" else plan_new(folder, cfg)
        print("檢查完成")
        text = json.dumps(r, ensure_ascii=False, indent=1)
    elif kind == "back":
        text = apply_back(folder, cfg, a.overwrite)
    else:
        mp = json.loads(a.map) if a.map else {c["name"]: c["guess"] for c in plan_new(folder, cfg)["classes"]}
        text = apply_new(folder, cfg, mp, a.reviewed)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    if a.mode == "apply" or not a.out:
        print(text)


if __name__ == "__main__":
    main()
