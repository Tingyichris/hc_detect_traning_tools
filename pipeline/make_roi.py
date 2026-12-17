"""畫 ROI（只保留輸送帶範圍）。存成和 D:/AI/plate_detect 相同格式的 JSON（0~1 正規化頂點），兩邊可以互相複製。

用法：
    python pipeline/make_roi.py                    # 從鏡頭抓一張畫面來畫
    python pipeline/make_roi.py --image 某張圖.jpg  # 用一張圖來畫
    python pipeline/make_roi.py --show             # 不畫，只看目前 ROI＋亮度對比處理後的樣子

操作：
    滑鼠左鍵  加一個點（沿著輸送帶外緣點一圈）
    滑鼠右鍵  刪掉最後一個點
    C         全部清除重畫
    Enter     存檔（同時跳出「處理後」預覽：這就是模型看到、存去訓練的畫面）
    Esc       取消
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import Roi, enhance, load_config, load_roi_polygon, put_text, save_roi_polygon

pts: list[tuple[int, int]] = []


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN and pts:
        pts.pop()


def grab(cfg, image, source=None):
    if image:
        frame = cv2.imread(image)
        if frame is None:
            raise SystemExit(f"讀不到圖片：{image}")
        return frame
    cam = int(source) if source is not None else cfg["camera"]
    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
    ok, frame = False, None
    for _ in range(15):            # 前幾格曝光還沒穩定
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"讀不到 {cam} 號鏡頭畫面（鏡頭有插好嗎？）")
    return frame


def show_processed(cfg, frame, out_path: Path):
    roi = Roi(str(out_path), cfg.get("roi_crop", True))
    proc = enhance(roi.apply(frame)[0], cfg.get("preprocess"))
    prev = out_path.with_name(out_path.stem + "_preview.jpg")
    cv2.imwrite(str(prev), proc)
    vis = cv2.copyMakeBorder(proc, 0, 30, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    put_text(vis, "處理後畫面（模型看到的樣子），按任意鍵關閉", (8, vis.shape[0] - 26), 17)
    cv2.imshow("processed", vis)
    cv2.waitKey(0)
    print(f"預覽圖：{prev}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--config")
    ap.add_argument("--source", help="鏡頭編號（預設用 config 的 camera）")
    ap.add_argument("--show", action="store_true", help="只預覽目前 ROI＋前處理")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg.get("roi_file") or "D:/AI_train/config/roi.json")
    if out.suffix.lower() != ".json":
        out = out.with_suffix(".json")
    frame = grab(cfg, args.image, args.source)
    h, w = frame.shape[:2]

    if args.show:
        if not out.exists():
            raise SystemExit(f"還沒有 ROI：{out}")
        show_processed(cfg, frame, out)
        cv2.destroyAllWindows()
        return

    if out.exists():                 # 先載入現有的 ROI，方便微調
        poly = load_roi_polygon(out, w, h)
        if poly is not None:
            pts.extend((int(x), int(y)) for x, y in poly)

    win = "ROI"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    help_txt = "左鍵 加點　右鍵 刪最後一點　C 清除　Enter 存檔　Esc 取消"
    while True:
        vis = frame.copy()
        if len(pts) >= 3:
            shade = vis.copy()
            cv2.fillPoly(shade, [np.array(pts)], (0, 255, 0))
            vis = cv2.addWeighted(vis, 0.75, shade, 0.25, 0)
        for p in pts:
            cv2.circle(vis, p, 5, (0, 255, 255), -1)
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts)], len(pts) >= 3, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(vis, (0, 0), (w, 30), (0, 0, 0), -1)
        put_text(vis, help_txt, (8, 4), 18)
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            print("已取消，沒有存檔")
            break
        if k in (ord("c"), ord("C")):
            pts.clear()
        if k in (13, 10) and len(pts) >= 3:
            save_roi_polygon(out, pts, w, h)
            print(f"已存：{out}")
            cv2.destroyWindow(win)
            show_processed(cfg, frame, out)
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
