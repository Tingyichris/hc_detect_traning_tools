"""只錄影、不跑模型：鏡頭維持滿速，畫面最順。錄好後再用「切圖標註」每 0.33 秒挑最清楚的一格。

用法：
    python pipeline/record.py               # 用 config 的鏡頭
    python pipeline/record.py --source 0

按鍵（先點一下錄影畫面）：
    R      開始 / 停止錄影（可以錄好幾段）
    [ ]    曝光時間 短 / 長（短＝比較不糊但比較暗；盤子有拖影就按 [ ）
    A      回到自動曝光
    Q      結束
畫面上的「清晰度」數字越高越清楚，調曝光時可以參考。

影片存在 config 的 videos_dir（預設 D:/AI_train/videos/raw），檔名是開始錄影的時間。
"""
from __future__ import annotations

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common import PIPELINE_DIR, Roi, load_config, load_roi_polygon, put_text, write_json

WIN = "record"


def open_camera(cfg, source):
    cam = int(source) if source is not None else int(cfg["camera"])
    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # MJPG 才跑得到 720p 30fps
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
    cap.set(cv2.CAP_PROP_FPS, cfg.get("camera_fps", 30))
    if not cap.isOpened():
        raise SystemExit(f"打不開 {cam} 號鏡頭（鏡頭有插好嗎？是不是被其他程式佔用？）")
    return cap, cam


def set_exposure(cap, value):
    if value == "auto":
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)      # DirectShow：0.75＝自動
    else:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)      # 0.25＝手動
        cap.set(cv2.CAP_PROP_EXPOSURE, float(value))


def save_exposure(value):
    p = PIPELINE_DIR / "config.yaml"
    t = p.read_text(encoding="utf-8")
    t = re.sub(r"^(camera_exposure:\s*)([^#\n]*?)(\s*#.*)?$",
               lambda m: m.group(1) + str(value) + (m.group(3) or ""), t, count=1, flags=re.M)
    p.write_text(t, encoding="utf-8")


def sharpness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if g.size == 0:
        return 0.0
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--source", help="鏡頭編號（預設用 config 的 camera）")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cap, cam = open_camera(cfg, args.source)
    exposure = cfg.get("camera_exposure", "auto")
    exposure = "auto" if exposure in (None, "", "auto") else float(exposure)
    exp0 = exposure
    set_exposure(cap, exposure)
    roi = Roi(cfg.get("roi_file"), True)
    vd = Path(cfg["videos_dir"])
    vd.mkdir(parents=True, exist_ok=True)

    stamps: list[float] = []
    writer, cur, rec_start, n_rec = None, None, 0.0, 0
    videos = []
    poly = None
    print(f"{cam} 號鏡頭。先點一下錄影畫面，再按：R＝開始/停止錄影　[ ]＝曝光短/長　A＝自動曝光　Q＝結束")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("讀不到鏡頭畫面")
            break
        now = time.time()
        stamps.append(now)
        stamps = stamps[-60:]
        fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 5 else 0.0
        if writer is not None:
            writer.write(frame)
            n_rec += 1

        # ---- 預覽 ----
        h, w = frame.shape[:2]
        if poly is None and roi.ok and roi.path.suffix.lower() == ".json":
            poly = load_roi_polygon(roi.path, w, h)
        crop = roi.apply(frame)[0] if roi.ok else frame
        sharp = sharpness(cv2.resize(crop, None, fx=0.5, fy=0.5))
        vis = frame.copy()
        if poly is not None:
            cv2.polylines(vis, [poly], True, (0, 255, 255), 1, cv2.LINE_AA)
        sc = min(1.0, 1100 / w)
        if sc < 1:
            vis = cv2.resize(vis, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        vis = cv2.copyMakeBorder(vis, 36, 34, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        exp_txt = "自動" if exposure == "auto" else f"{exposure:g}"
        state = f"● 錄影中 {int(now - rec_start) // 60:02d}:{int(now - rec_start) % 60:02d}" if writer else "待命（按 R 開始錄影）"
        put_text(vis, f"{state}　　FPS {fps:4.1f}　　曝光 {exp_txt}　　清晰度 {sharp:5.0f}", (10, 7), 18,
                 (80, 80, 255) if writer else (230, 230, 230))
        put_text(vis, "R 開始/停止錄影　[ ] 曝光短/長（短＝不糊但較暗）　A 自動曝光　Q 結束",
                 (10, vis.shape[0] - 28), 17, (200, 200, 200))
        cv2.imshow(WIN, vis)
        k = cv2.waitKey(1) & 0xFF
        if ord("A") <= k <= ord("Z"):
            k += 32
        if k == ord("q") or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord("r"):
            if writer is None:
                rate = float(np.clip(round(fps) if fps else 30, 5, 60))
                cur = vd / f"{datetime.now():%Y%m%d_%H%M%S}.mp4"
                writer = cv2.VideoWriter(str(cur), cv2.VideoWriter_fourcc(*"mp4v"), rate, (w, h))
                rec_start, n_rec = now, 0
                print(f"開始錄影：{cur.name}（{rate:.0f} fps）")
            else:
                writer.release()
                writer = None
                dur = now - rec_start
                write_json(cur.with_suffix(".json"), {"camera": cam, "frames": n_rec, "seconds": round(dur, 2),
                                                      "fps_measured": round(n_rec / max(dur, 1e-6), 2),
                                                      "exposure": exposure, "size": [w, h]})
                videos.append(cur)
                print(f"停止錄影：{cur.name}，{dur:.0f} 秒")
        if k == ord("["):
            exposure = (-5.0 if exposure == "auto" else exposure - 1)
            set_exposure(cap, exposure)
        if k == ord("]"):
            exposure = (-5.0 if exposure == "auto" else min(0.0, exposure + 1))
            set_exposure(cap, exposure)
        if k == ord("a"):
            exposure = "auto"
            set_exposure(cap, exposure)

    if writer is not None:                          # 錄影中直接按 Q：也要存好
        writer.release()
        dur = time.time() - rec_start
        write_json(cur.with_suffix(".json"), {"camera": cam, "frames": n_rec, "seconds": round(dur, 2),
                                              "fps_measured": round(n_rec / max(dur, 1e-6), 2),
                                              "exposure": exposure, "size": [w, h]})
        videos.append(cur)
    cap.release()
    cv2.destroyAllWindows()
    if exposure != exp0:
        save_exposure(exposure)
        print(f"曝光設定 {exposure} 已存進 config（下次錄影沿用）")
    if videos:
        print(f"\n錄好 {len(videos)} 段影片：")
        for v in videos:
            print(f"VIDEO:{v}")
    else:
        print("沒有錄影（要按 R 才會開始錄）")


if __name__ == "__main__":
    main()
