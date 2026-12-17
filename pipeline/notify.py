"""Windows 右下角通知（不需要安裝任何套件）。點通知會打開指定的檔案或資料夾。

測試：python pipeline/notify.py
"""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"


def toast(title: str, body: str, open_path: str | Path | None = None) -> bool:
    launch = ""
    if open_path:
        launch = f' activationType="protocol" launch="{escape(Path(open_path).resolve().as_uri(), {chr(34): "&quot;"})}"'
    xml = (f'<toast{launch}><visual><binding template="ToastGeneric">'
           f'<text>{escape(title)}</text><text>{escape(body)}</text></binding></visual></toast>')
    ps = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null;"
        "$x = New-Object Windows.Data.Xml.Dom.XmlDocument;"
        f"$x.LoadXml(@'\n{xml}\n'@);"
        "$t = New-Object Windows.UI.Notifications.ToastNotification $x;"
        f"[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{APP_ID}').Show($t)"
    )
    enc = base64.b64encode(ps.encode("utf-16-le")).decode()
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                           capture_output=True, timeout=20)
        ok = r.returncode == 0
    except Exception:
        ok = False
    print(f"[通知] {title}：{body}" + ("" if ok else "（系統通知失敗，只顯示在這裡）"))
    return ok


if __name__ == "__main__":
    toast("盤子標註", "這是一則測試通知，點我會打開 D:\\AI_train", "D:/AI_train")
