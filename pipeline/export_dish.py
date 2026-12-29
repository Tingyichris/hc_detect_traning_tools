"""匯出某道菜：把有這道菜的圖和標記，複製到一個新資料夾（原本的檔案只讀，不會動）。

輸出：data/exports/菜名_日期_時間/
    xxx.jpg + xxx.json（LabelMe 格式，同名的是一對）、說明.txt

用法：
    python pipeline/export_dish.py --dish d007            # 菜單代號或菜名都可以，可以一次好幾道
    python pipeline/export_dish.py --dish 紫莓雲朵 海膽 --keep-all   # 同一張圖上別道菜的標記也留著
"""
from __future__ import annotations

import argparse
import copy
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import dish as DSH
from common import class_roles, load_config, read_json, write_json
from import_labels import MANIFEST


def exports_dir(cfg) -> Path:
    return Path(cfg["releases_dir"]).parent / "exports"


def export(cfg, ids: list[str], names: dict[str, str], keep_all: bool = False,
           only: set[str] | None = None) -> tuple[Path | None, dict]:
    """only：只匯出這幾盤（"標註檔相對路徑#group_id"，品項頁自己挑的）；ids 就不看，沒取名的也可以。"""
    root, roles = Path(cfg["sessions_dir"]), class_roles(cfg)
    title = "、".join(names[i] for i in ids) if len(ids) <= 3 else f"{len(ids)}道菜"
    if only:
        title += f"_挑選{len(only)}盤" if title else f"挑選{len(only)}盤"
    title = re.sub(r'[\\/:*?"<>|]', "_", title)
    out = exports_dir(cfg) / f"{title}_{datetime.now():%Y%m%d_%H%M%S}"
    tmp = out.with_name(out.name + "_未完成")            # 做完才改名，中途停掉時看得出來不完整
    plates, st, manifest = Counter(), Counter(), {}
    files = [p for p in sorted(root.glob("*/*/*.json")) if p.name != "session.json"]
    if only:
        rels = {k.rsplit("#", 1)[0] for k in only}
        files = [p for p in files if p.relative_to(root).as_posix() in rels]
    for n, jp in enumerate(files, 1):
        if n % 500 == 0:
            print(f"檢查標註檔 {n} / {len(files)}")
        try:
            d = read_json(jp)
        except Exception:
            st["讀不到"] += 1
            continue
        if d.get("flags", {}).get("discard"):
            continue
        keep, hit = set(), []
        orig = {id(s): copy.deepcopy(s) for s in d.get("shapes", [])}
        gs = DSH.groups_of(d, roles)
        for gid, g in gs.items():
            dsh, _ = DSH.group_dish(g)
            if dsh in names and not g["food"] and not DSH.group_masks(g, d["imageHeight"], d["imageWidth"], gs)[1].any():
                st["看不到菜"] += not only and dsh in ids              # 被前盤擋住，看不到自己的菜（和品項頁一樣不算這道菜）
                dsh = None
            chosen = f"{jp.relative_to(root).as_posix()}#{gid}" in only if only else dsh in ids
            if chosen:
                hit.append(dsh)
                st["沒畫菜的框"] += not g["food"]
            if chosen or keep_all:
                for s in g["plate"] + g["food"]:
                    keep.add(id(s))
                    if dsh in names:                      # 菜名直接寫進標記，不用再查代號
                        s.setdefault("flags", {})["dish_name"] = names[dsh]
                        s["description"] = names[dsh]
        if not hit:
            continue
        img = jp.with_suffix(".jpg")
        if not img.exists():
            st["找不到圖"] += 1
            continue
        session = jp.parent.parent.name
        stem = jp.stem if jp.stem.startswith(session) else f"{session}_{jp.stem}"
        if (tmp / f"{stem}.json").exists():               # 不同資料夾有同名的圖：不要互相蓋掉
            stem = f"{jp.parent.name}_{stem}"
        tmp.mkdir(parents=True, exist_ok=True)
        if not keep_all:
            d["shapes"] = [s for s in d["shapes"] if id(s) in keep]
        manifest[stem] = {"src": jp.relative_to(root).as_posix(), "orig": [orig[id(s)] for s in d["shapes"]]}
        d["imagePath"], d["imageData"] = f"{stem}.jpg", None
        shutil.copy2(img, tmp / f"{stem}.jpg")
        write_json(tmp / f"{stem}.json", d)
        plates.update(hit)
        st["張"] += 1
        st["還沒審查"] += not d.get("flags", {}).get("reviewed")
    if not st["張"]:
        return None, {"plates": plates, "st": st}
    lines = [f"匯出時間：{datetime.now():%Y-%m-%d %H:%M}", f"圖片：{st['張']} 張", ""]
    lines += [f"{names[i]}（{i}）：{plates[i]} 盤" for i in ids]
    rest = sum(n for i, n in plates.items() if i not in ids)
    if rest:
        lines.append(f"還沒取名或不是菜：{rest} 盤")
    lines += ["", "每張圖有兩個同名的檔案：.jpg 是圖片，.json 是標記（LabelMe 格式）。",
              "標記裡 plate 是盤子、food 是菜；group_id 相同的是同一盤；菜名在 description 和 flags 的 dish_name。",
              "同一張圖上別道菜的標記：" + ("有保留。" if keep_all else
                                          "沒有放進來。圖上還是看得到那些菜，拿去訓練時會被當成背景。")]
    if st["沒畫菜的框"]:
        lines.append(f"注意：有 {st['沒畫菜的框']} 盤只有盤子的框，還沒畫菜的框。")
    if st["看不到菜"]:
        lines.append(f"另外有 {st['看不到菜']} 盤被前面的盤子擋住、看不到自己的菜，沒有算進來。")
    if st["還沒審查"]:
        lines.append(f"注意：有 {st['還沒審查']} 張的輪廓還沒有人工審查過（菜名是人確認的）。")
    for k in ("讀不到", "找不到圖"):
        if st[k]:
            lines.append(f"注意：{k}的有 {st[k]} 個，已略過。")
    lines += ["", f"「{MANIFEST}」請留著：改完標記要匯入回去時，靠它找到原本的標註。"]
    write_json(tmp / MANIFEST, {"exported": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "files": manifest})
    (tmp / "說明.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    tmp.rename(out)
    return out, {"plates": plates, "st": st, "text": "\n".join(lines)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--dish", nargs="+", required=True, help="菜單代號或菜名，可以好幾個")
    ap.add_argument("--keep-all", action="store_true", help="同一張圖上別道菜的標記也留著")
    a = ap.parse_args()
    cfg = load_config(a.config)
    names = {d["id"]: d["name"] for d in DSH.load_menu(cfg)["dishes"]}
    by_name = {v: k for k, v in names.items()}
    ids = list(dict.fromkeys(x if x in names else by_name.get(x, "") for x in a.dish))
    if "" in ids:
        sys.exit("菜單裡沒有：" + "、".join(x for x in a.dish if x not in names and x not in by_name))
    out, r = export(cfg, ids, names, a.keep_all)
    if out is None:
        sys.exit("沒有找到這道菜的圖")
    print(r["text"])
    print(f"EXPORT:{out}")


if __name__ == "__main__":
    main()
