"""接鏡頭邊錄邊標：即時推論 + 追蹤 + 自動分流存檔 + 通知你要檢查哪裡。

用法：
    python pipeline/live_capture.py --source 影片.mp4 --every 0.33   # ★建議：錄好的影片每 0.33 秒挑最清楚的一格標註
    python pipeline/live_capture.py                     # 用 config 裡的鏡頭（邊錄邊標，比較糊）
    python pipeline/live_capture.py --source 1          # 第二支鏡頭
    python pipeline/live_capture.py --source 影片.mp4   # 用錄好的影片跑同樣流程

按鍵：先用滑鼠點一下「錄影畫面視窗」，再按鍵盤（在黑色命令視窗裡按沒有用）。畫面最下方也有提示。
    S  把目前畫面送審（看到模型標錯時按）
    R  開始 / 停止錄原始影片
    P  暫停 / 繼續自動存檔（只看不存）
    Q  結束（會自動產生審查報告並通知）

畫面處理順序（和 D:/AI/plate_detect 正式上線時一樣）：
    鏡頭原始畫面 → ROI 裁切＋外面塗黑 → 亮度/對比（clean_contrast）→ 模型 → 存檔

每個存下來的畫面 = 一張 jpg + 一個同名 json（LabelMe 格式，用 review_tool.py 修改），分三個資料夾：
    confident/  高信心，預設直接進訓練
    review/     需要你檢查修改
    empty/      沒有盤子的畫面（負樣本）
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import (REASON_TEXT, Roi, box_iou, class_roles, dhash, draw_shapes, enhance, hamming, load_config, make_labelme,
                    plate_geometry, put_text, touches_border, write_json, enabled_classes)
from dish import DishClassifier
from foodinfer import infer_image
from notify import toast
import outliner
from refine import plate_like, refine_all, refine_plate
from review_report import build_report

WIN = "plate live"
COLORS = {"confident": (80, 200, 80), "review": (0, 165, 255), "empty": (160, 160, 160)}


class Analyzer:
    """每一格：取出盤子幾何，依追蹤歷史判斷哪些盤子需要人工檢查。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.roles = class_roles(cfg)
        self.tracks: dict[int, dict] = {}
        self.idx = 0

    def __call__(self, result, h, w, frame=None):
        cfg = self.cfg
        self.idx += 1
        plates = []
        if result.masks is not None and result.boxes is not None:
            ids = result.boxes.id
            ids = ids.int().cpu().tolist() if ids is not None else [None] * len(result.boxes)
            confs = result.boxes.conf.cpu().tolist()
            boxes = result.boxes.xyxy.cpu().numpy()
            names = getattr(result, "names", None) or {}
            clss = result.boxes.cls.int().cpu().tolist() if result.boxes.cls is not None else [0] * len(result.boxes)
            labels = [str(names.get(c, "plate")) for c in clss]
            roles = self.roles
            masks = []
            for k in range(len(result.boxes)):
                m = result.masks.data[k].cpu().numpy() > 0.5
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                masks.append(m)
            # 盤子精修：模型的遮罩像方框時，用顏色找出真正的盤面（挖掉菜）
            refined = refine_all(frame, masks, cfg.get("refine", "auto"), cfg.get("refine_box_thr", 0.88)) \
                if frame is not None else [(m, "skip") for m in masks]
            for k, (m, rstate) in enumerate(refined):
                if roles.get(labels[k], "plate") != "plate":
                    continue                      # 模型的菜／其他類別：不當成盤子（菜會從盤子的洞自動產生）
                g = plate_geometry(m, cfg["food_hull_ratio"])
                if g is None:
                    continue
                tid = ids[k] if ids[k] is not None else -(k + 1)   # 沒有追蹤 ID 時給負號暫時編號
                g.update(label=labels[k] if labels[k] in roles else "plate", tid=tid, conf=confs[k], pred_box=boxes[k].tolist(), refine=rstate,
                         border=touches_border(g["bbox"], w, h, cfg["border_margin"]))
                plates.append(g)

        seen = set()
        for p in plates:
            r = []
            if p["conf"] < cfg["conf_high"]:
                r.append("low_conf")
            if p["refine"] not in ("ok", "skip"):
                r.append("refine_failed")
            elif p["refine"] == "skip" and box_iou(p["pred_box"], p["bbox"]) < cfg["box_mask_iou"]:
                r.append("box_mismatch")
            if len(p["outers"]) > 1:
                r.append("fragmented")
            prev = self.tracks.get(p["tid"])
            if prev and prev["last"] == self.idx - 1 and not p["border"] and not prev["border"]:
                if abs(p["area"] / max(1, prev["area"]) - 1) > cfg["area_jump"]:
                    r.append("area_jump")
                a0 = (prev["bbox"][2] - prev["bbox"][0]) / max(1, prev["bbox"][3] - prev["bbox"][1])
                a1 = (p["bbox"][2] - p["bbox"][0]) / max(1, p["bbox"][3] - p["bbox"][1])
                if abs(a1 / max(1e-6, a0) - 1) > cfg["aspect_jump"]:
                    r.append("aspect_jump")
            if prev is None and p["tid"] > 0 and not p["border"] and self.idx > 30:
                r.append("new_mid")
            p["reasons"] = r
            seen.add(p["tid"])
            self.tracks[p["tid"]] = {"area": p["area"], "bbox": p["bbox"], "border": p["border"], "last": self.idx}

        # 上一格還在、不在邊緣，這一格卻不見了 → 可能漏偵測
        missing = [{"tid": t, "bbox": v["bbox"]} for t, v in self.tracks.items()
                   if t > 0 and t not in seen and v["last"] == self.idx - 1 and not v["border"]]
        self.tracks = {t: v for t, v in self.tracks.items() if self.idx - v["last"] < 90}

        reasons = sorted({x for p in plates for x in p["reasons"]} | ({"missing"} if missing else set()))
        bucket = "review" if reasons else ("confident" if plates else "empty")
        return plates, missing, bucket, reasons


def propose_missing(frame, plates, missing, cfg):
    """模型這格漏掉的盤子：在上一格的位置用顏色找盤面，找到就直接補一個多邊形（標成待確認）。"""
    if not missing:
        return plates, missing
    h, w = frame.shape[:2]
    occ = np.zeros((h, w), np.uint8)
    for p in plates:
        cv2.fillPoly(occ, [o.astype(np.int32) for o in p["outers"]], 1)
    left, extra = [], []
    for mi in missing:
        x0, y0, x1, y1 = mi["bbox"]
        bw, bh = x1 - x0, y1 - y0
        X0, Y0 = max(0, int(x0 - 0.1 * bw)), max(0, int(y0 - 0.1 * bh))
        X1, Y1 = min(w, int(x1 + 0.1 * bw)), min(h, int(y1 + 0.1 * bh))
        m = np.zeros((h, w), np.uint8)
        m[Y0:Y1, X0:X1] = 1
        new, st = refine_plate(frame, m, occ > 0)
        g = plate_geometry(new.astype(np.uint8), cfg["food_hull_ratio"]) if st == "ok" else None
        if g is not None and g["area"] > 0.2 * bw * bh and plate_like(frame, new):
            g.update(tid=mi["tid"], conf=0.0, reasons=["missing"], refine="ok", auto_missing=True,
                     pred_box=list(map(float, mi["bbox"])), border=False)
            extra.append(g)
            occ[new] = 1
        else:
            left.append(mi)
    return plates + extra, left


def open_source(cfg, source):
    if source is None:
        source = cfg["camera"]
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
    else:
        cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"打不開來源：{source}")
    return cap


def sharpness(img) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def frame_source(cap, every, roi):
    """產生 (畫面, 影片第幾格, 影片秒數, 總格數)。every>0：每 every 秒挑最清楚（最不糊）的一格。"""
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if not every:
        i = 0
        while True:
            ok, raw = cap.read()
            if not ok:
                return
            yield raw, i, i / fps, total
            i += 1
    win = max(1, int(round(every * fps)))
    i, best = 0, None
    while True:
        ok, raw = cap.read()
        if not ok:
            break
        s = sharpness(roi.apply(raw)[0])
        if best is None or s > best[0]:
            best = (s, raw, i)
        i += 1
        if i % win == 0:
            yield best[1], best[2], best[2] / fps, total
            best = None
    if best is not None:
        yield best[1], best[2], best[2] / fps, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--source", help="鏡頭編號或影片路徑（預設用 config 的 camera）")
    ap.add_argument("--no-show", action="store_true", help="不開視窗（測試用）")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--every", type=float, default=None,
                    help="影片切圖：每幾秒挑最清楚的一格（例如 0.33）。沒給就逐格處理")
    args = ap.parse_args()
    cfg = load_config(args.config)

    model_path = Path(cfg["model"])
    if not model_path.exists():
        raise SystemExit(f"找不到模型權重：{model_path}")
    model = YOLO(str(model_path))
    roi = Roi(cfg.get("roi_file"), cfg.get("roi_crop", True))
    if not roi.ok:
        print("⚠ 沒有 ROI（pipeline/make_roi.py 可以畫），將使用整個畫面")
    pre = cfg.get("preprocess")
    cap = open_source(cfg, args.source)
    is_file = args.source is not None and not str(args.source).isdigit()
    every = (args.every if args.every is not None else cfg.get("sample_every")) if is_file else None  # 鏡頭即時模式不切
    sampling = bool(every)

    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    if is_file:                                              # 用影片檔名當 session 名稱，方便對照
        session = Path(args.source).stem
        k = 2
        while (Path(cfg["sessions_dir"]) / session).exists():
            session = f"{Path(args.source).stem}_{k}"
            k += 1
    sdir = Path(cfg["sessions_dir"]) / session
    for b in ("confident", "review", "empty"):
        (sdir / b).mkdir(parents=True, exist_ok=True)
    write_json(sdir / "session.json", {"model": str(model_path), "source": str(args.source or cfg["camera"]),
                                       "started": session, "every": every, "config": cfg})
    det_log = open(sdir / "detections.jsonl", "w", encoding="utf-8") if cfg.get("log_detections") else None

    analyzer = Analyzer(cfg)
    engine = str(cfg.get("outline_model") or "mine")        # 找盤子一律用自己的模型；邊緣可以交給 SAM 2 描
    if engine != "mine" and not sampling:
        engine = "mine"                                      # 邊錄邊標要即時，SAM 2 來不及
    if engine != "mine" and engine not in {e["key"] for e in outliner.available(cfg)}:
        raise SystemExit(f"找不到 SAM 2 的模型檔：{outliner.sam_path(cfg, engine)}")
    outlined = [0, 0]
    dish_cls = DishClassifier(cfg) if "food" in enabled_classes(cfg) else None
    last_save = {k: 0.0 for k in cfg["min_interval"]}
    last_hash = None
    saved = {"confident": 0, "review": 0, "empty": 0}
    saved_tids: set[int] = set()
    writer, recording, paused = None, bool(cfg.get("record_video")), False
    fps, t_prev, notified = 0.0, time.time(), 0

    print(f"Session：{sdir}")
    if sampling:
        print(f"影片切圖：每 {every} 秒挑最清楚的一格")
        print(f"描邊：{outliner.ENGINES[engine]}" + ("（每盤約 3 秒，會比平常久很多）" if engine != "mine" else ""))
    else:
        print("先點一下錄影畫面視窗，再按：S=送審  R=錄影  P=暫停存檔  Q=結束")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    for raw, vframe, vtime, total in frame_source(cap, every, roi):
        frame, (ox, oy) = roi.apply(raw)
        frame = enhance(frame, pre)
        h, w = frame.shape[:2]

        if recording and writer is None:
            vd = Path(cfg["videos_dir"]); vd.mkdir(parents=True, exist_ok=True)
            rh, rw = raw.shape[:2]
            writer = cv2.VideoWriter(str(vd / f"{session}_{analyzer.idx:06d}.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 20, (rw, rh))
        if not recording and writer is not None:
            writer.release(); writer = None
        if writer is not None:
            writer.write(raw)

        result = model.track(frame, persist=True, tracker=cfg["tracker"], conf=cfg["conf_low"],
                             imgsz=cfg["imgsz"], device=cfg["device"], retina_masks=cfg["retina_masks"],
                             verbose=False)[0]
        plates, missing, bucket, reasons = analyzer(result, h, w, frame)
        now = vtime if is_file else time.time()              # 影片用影片時間算存檔間隔
        if sampling and analyzer.idx % (30 if engine == "mine" else 5) == 0:
            done = f"{int(vtime) // 60}:{int(vtime) % 60:02d}"
            all_ = f"{int(total / src_fps) // 60}:{int(total / src_fps) % 60:02d}" if total else "?"
            print(f"處理到 {done} / {all_}　存檔 C:{saved['confident']} R:{saved['review']} E:{saved['empty']}")

        if det_log:
            det_log.write(json.dumps({"frame": analyzer.idx, "time": round(now, 3), "plates": [
                {"id": p["tid"], "conf": round(p["conf"], 3), "has_food": p["has_food"],
                 "bbox_xyxy": [p["bbox"][0] + ox, p["bbox"][1] + oy, p["bbox"][2] + ox, p["bbox"][3] + oy]}
                for p in plates]}) + "\n")

        key = 0xFF if args.no_show else cv2.waitKey(1) & 0xFF
        if ord("A") <= key <= ord("Z"):      # 大寫鎖定也能用
            key += 32
        forced = key == ord("s")
        if forced:
            bucket, reasons = "review", sorted(set(reasons) | {"manual"})

        # ---- 存檔判斷 ----
        do_save = False
        if forced:
            do_save = True
        elif sampling and bucket != "empty":
            # 切圖模式：每一張都存，只跳過和上一張幾乎一樣的（輸送帶停住時）
            hsh = dhash(frame)
            do_save = last_hash is None or hamming(hsh, last_hash) >= cfg.get("sample_dedup_dist", 3)
        elif not paused and now - last_save[bucket] >= cfg["min_interval"][bucket]:
            hsh = dhash(frame)
            new_look = last_hash is None or hamming(hsh, last_hash) >= cfg["dedup_hash_dist"]
            if bucket == "confident":   # 高信心：只有出現沒存過的盤子才存
                do_save = new_look and any(p["tid"] not in saved_tids for p in plates)
            else:
                do_save = new_look
        if do_save:
            stem = f"{session}_{(vframe if is_file else analyzer.idx):07d}"
            cv2.imwrite(str(sdir / bucket / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            meta = {"session": session, "frame": analyzer.idx, "bucket": bucket, "reasons": reasons,
                    "roi_offset": [ox, oy], "model": model_path.name}
            if is_file:
                meta.update(video=str(args.source), video_frame=vframe, video_time=round(vtime, 3))
            sp, sm = propose_missing(frame, plates, missing, cfg) if missing else (plates, missing)
            lm = make_labelme(f"{stem}.jpg", h, w, sp, sm, meta)
            if "food" in enabled_classes(cfg):   # 已升級加入菜：和舊資料一樣，從盤子推算出菜（高出盤緣的也算）
                infer_image(lm, frame, class_roles(cfg), cfg["food_hull_ratio"])
            if engine != "mine":
                n_ok, n_bad = outliner.redo_labelme(cfg, lm, frame, engine)
                outlined[0] += n_ok
                outlined[1] += n_bad
            if "food" in enabled_classes(cfg):
                if dish_cls:
                    dish_cls(lm, frame)                # 有品項模型：順便猜每盤是什麼菜（人確認前不算數）
            write_json(sdir / bucket / f"{stem}.json", lm)
            last_save[bucket], last_hash = now, dhash(frame)
            saved[bucket] += 1
            if bucket == "confident":
                saved_tids.update(p["tid"] for p in plates)
            n = cfg.get("notify_every", 0)
            if bucket == "review" and n and saved["review"] // n > notified:
                notified = saved["review"] // n
                toast("盤子標註：有新的待審畫面", f"這次錄影已累積 {saved['review']} 張需要檢查", sdir / "review")

        if args.max_frames and analyzer.idx >= args.max_frames:
            break
        if args.no_show:
            continue

        # ---- 畫面顯示 ----
        shapes = make_labelme("", h, w, plates, missing, {})["shapes"]
        vis = draw_shapes(frame, shapes)
        dt = now - t_prev; t_prev = now
        fps = 0.9 * fps + 0.1 * (1 / dt if dt > 0 else 0)
        hud = (f"FPS {fps:4.1f} | {bucket} | saved C:{saved['confident']} "
               f"R:{saved['review']} E:{saved['empty']}")
        if vis.shape[1] < 900:               # ROI 裁切後可能很窄，放大一點讓字看得清楚
            sc = 900 / vis.shape[1]
            vis = cv2.resize(vis, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(vis, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[bucket], 2)
        vis = cv2.copyMakeBorder(vis, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        put_text(vis, "按鍵（先點一下這個視窗）：S 送審這張　R 錄影開/關　P 暫停存檔　Q 結束" if not sampling
                 else "影片切圖中（Q 中斷）",
                 (8, vis.shape[0] - 28), 18, (255, 255, 255))
        if recording:
            cv2.circle(vis, (vis.shape[1] - 18, 14), 7, (0, 0, 255), -1)
        if paused:
            cv2.putText(vis, "PAUSED", (vis.shape[1] - 110, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.imshow(WIN, vis)
        if key == ord("q"):
            break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:   # 按了視窗右上角的 X
            break
        if key == ord("r"):
            recording = not recording
        if key == ord("p"):
            paused = not paused

    else:
        print("來源結束或讀不到畫面")
    cap.release()
    if writer is not None:
        writer.release()
    if det_log:
        det_log.close()
    cv2.destroyAllWindows()
    print(f"\n完成。存檔數 {saved} → {sdir}")
    if engine != "mine":
        print(f"{outliner.ENGINES[engine]} 描了 {outlined[0]} 盤" + (f"，{outlined[1]} 盤描不出來、保留你的模型描的" if outlined[1] else ""))

    report, pending = build_report(cfg)
    if saved["review"] or pending:
        toast("盤子標註：錄影結束", f"本次 {saved['review']} 張待審，全部共 {pending} 張未檢查。點這裡看報告", report)
        if cfg.get("open_report_on_exit") and not args.no_show:
            import os
            os.startfile(report)


if __name__ == "__main__":
    main()
