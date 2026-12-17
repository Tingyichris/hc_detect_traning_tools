"""產生審查報告（HTML）：列出所有還沒檢查的畫面，紅框標出要看的位置，依優先順序排。

用法：
    python pipeline/review_report.py          # 產生並打開報告
報告位置：D:/AI_train/work/review_report.html
"""
from __future__ import annotations

import html
import os
from datetime import datetime
from pathlib import Path

import cv2

from common import REASON_PRIORITY, REASON_TEXT, draw_shapes, load_config, read_json


def _items(cfg):
    for sdir in sorted(Path(cfg["sessions_dir"]).glob("*"), reverse=True):
        rdir = sdir / "review"
        if not rdir.is_dir():
            continue
        for jp in sorted(rdir.glob("*.json")):
            d = read_json(jp)
            reasons = d.get("meta", {}).get("reasons", [])
            flags = d.get("flags", {})
            yield {"json": jp, "img": jp.with_suffix(".jpg"), "data": d, "reasons": reasons,
                   "reviewed": bool(flags.get("reviewed")), "discard": bool(flags.get("discard")),
                   "has_check": any(s["label"] == "_check" for s in d.get("shapes", [])),
                   "priority": max([REASON_PRIORITY.get(r, 1) for r in reasons] or [1]),
                   "session": sdir.name}


def build_report(cfg=None):
    cfg = cfg or load_config()
    work = Path(cfg["sessions_dir"]).parent
    assets = work / "report_assets"
    assets.mkdir(parents=True, exist_ok=True)
    items = list(_items(cfg))
    pending = [i for i in items if not i["reviewed"] and not i["discard"]]
    stuck = [i for i in items if i["reviewed"] and i["has_check"]]
    pending.sort(key=lambda i: (-i["priority"], i["session"], i["json"].name))

    cards = []
    for i in pending + stuck:
        thumb = assets / f"{i['img'].stem}.jpg"
        if i["img"].exists() and (not thumb.exists() or thumb.stat().st_mtime < i["json"].stat().st_mtime):
            img = cv2.imread(str(i["img"]))
            vis = draw_shapes(img, i["data"]["shapes"])
            s = 520 / max(vis.shape[1], 1)
            if s < 1:
                vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(thumb), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        why = "".join(f"<li>{html.escape(REASON_TEXT.get(r, r))}</li>" for r in i["reasons"])
        plates = [s for s in i["data"]["shapes"] if s["label"] == "plate" and str(s.get("description", "")).startswith("⚠")]
        detail = "".join(f"<li>#{s.get('group_id')}：{html.escape(s['description'])}</li>" for s in plates)
        tag = ("<span class='bad'>已勾確認但還有 _check 框，請刪掉</span>" if i in stuck
               else f"<span class='p{i['priority']}'>優先度 {i['priority']}</span>")
        cards.append(f"""<div class='card'><img src='{thumb.resolve().as_uri()}'>
<div class='info'>{tag}<ul>{why}</ul><ul class='detail'>{detail}</ul>
<code>{html.escape(str(i['json']))}</code></div></div>""")

    done = sum(i["reviewed"] for i in items)
    folders = sorted({str(i["json"].parent) for i in pending})
    folder_html = "".join(f"<li><a href='{Path(f).as_uri()}'>{html.escape(f)}</a></li>" for f in folders)
    page = f"""<!DOCTYPE html><html lang='zh-Hant'><meta charset='utf-8'><title>盤子審查報告</title>
<style>
body{{font-family:'Microsoft JhengHei',sans-serif;margin:24px;background:#f6f7f9;color:#222}}
h1{{font-size:22px}} .sum{{font-size:15px;margin-bottom:12px}}
.legend span{{display:inline-block;margin-right:16px}}
.card{{display:flex;gap:16px;background:#fff;border-radius:8px;padding:12px;margin:12px 0;box-shadow:0 1px 3px #0002}}
.card img{{max-width:520px;border-radius:4px}} .info{{font-size:14px}} code{{font-size:12px;color:#555;word-break:break-all}}
.p3{{background:#d33;color:#fff;padding:2px 8px;border-radius:4px}} .p2{{background:#f80;color:#fff;padding:2px 8px;border-radius:4px}}
.p1{{background:#888;color:#fff;padding:2px 8px;border-radius:4px}} .bad{{background:#900;color:#fff;padding:2px 8px;border-radius:4px}}
.detail{{color:#555}}
</style>
<h1>盤子審查報告</h1>
<div class='sum'>產生時間 {datetime.now():%Y-%m-%d %H:%M}　｜　待檢查 <b>{len(pending)}</b> 張　｜　已完成 {done} 張</div>
<div class='legend'><span style='color:#2a2'>■ 綠＝盤面多邊形</span><span style='color:#c90'>■ 黃＝盤中間的菜</span>
<span style='color:#08f'>■ 藍＝水平外框</span><span style='color:#d00'>■ 紅＝要檢查的盤子／? 框＝可能漏掉的盤子</span></div>
<h3>怎麼處理</h3><ol>
<li>到 D:\\AI_train 雙擊 <b>3_審查標註.bat</b>，會依下面的順序一張一張打開（不用另外安裝軟體）</li>
<li>依卡片說明修改：拖曳點修盤緣，B 筆刷可加／擦盤子範圍，F 畫菜；紅色 <b>?</b> 框確認後按 C 刪掉</li>
<li>每張看完按 <b>空白鍵</b>＝確認並下一張；整張不要了按 <b>K</b>＝丟棄</li>
<li>這份報告會在審查工具關掉時自動更新，重新整理這個網頁就好</li></ol>
<ul>{folder_html}</ul>
{''.join(cards) or '<p>目前沒有待檢查的畫面。</p>'}
</html>"""
    out = work / "review_report.html"
    out.write_text(page, encoding="utf-8")
    return out, len(pending)


if __name__ == "__main__":
    out, n = build_report()
    print(f"待檢查 {n} 張 → {out}")
    os.startfile(out)
