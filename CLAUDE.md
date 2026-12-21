# 專案規則

## 推版（每次完成都要做）
- 每完成一項工作（改程式、改文件、改設定），就 commit 並 push 到 GitHub（origin，main 分支），不用再問。
- commit 訊息用繁體中文簡短說明做了什麼。
- 不要 commit 資料和模型：`work/`、`data/`、`*.pt`、`*.zip`、影片、`models/promote_log.json`（.gitignore 已排除）。
- push 失敗（例如衝突、沒有權限）就停下來告訴使用者，不要 force push。

## 溝通
- 使用者看繁體中文；說明要用一般人看得懂的話，少用術語。
- 文件放在本機 `docs/`（md 和 html 兩份都要更新），不要只給連結。

## 進度與規劃
- 品項辨識的規劃與進度：`docs/品項辨識規劃.md`（做完一步就更新「進度」表）。
