# EXP8 結果 — B8：Table 5 加跑 seed 43、44（learned pos）

## 結論

1. **Table 5（joint > video-only）依事先訂的判準通過。** 3 個 seed 都是 B > A，best `val_acc` 平均差 +1.37 pt（門檻 1.0）。
2. **優勢小，且取決於評估方式。** Video-level 平均 +0.88 pt，95% CI −0.27 ～ +2.02，包含 0；只看中央 clip 則沒有差距（−0.05）。適合的寫法是「小幅且方向大致一致的優勢，約 1 pt」，不是重現論文的 +5.9 pt（Table 5，K600，ViT-L）。
3. **B3 / B4 的 +6.44 / +4.08 pt 不應再引用為 joint training 的效果。** 換掉不合的 position embedding 後，大部分差距消失。
4. **模型沒有用到時間順序。** 打亂或倒放 frame，video-level 準確率變化都在 ±0.4 pt 內（見「時間順序測試」）。
5. 結論限於 learned pos、3 epochs、ImageNet ViT-B/16 初始化，不是論文的 fixed sincos 設定。

## 設定

Recipe 與初始權重同 B7（`docs/EXP7_RESULTS.md`）；seed 42 直接使用 B6 control（A）與 B7（B）。

執行：`scripts/run_b8.sh`，基於 commit `0bce559`，2026-12-24 09:37 → 12-25 00:59，共 15.4 h。

## 訓練時的 `val_acc`

| Run | TB ver | best | final | 各 epoch 末 | 最低 `val_loss` | best `val_img_acc` |
|---|---|---|---|---|---|---|
| A s42 | 23 | 75.08（ep3.0） | 75.08 | 71.61 / 74.78 / 75.08 | 1.620 | — |
| A s43 | 26 | 75.55（ep3.0） | 75.55 | 70.19 / 75.13 / 75.55 | 1.603 | — |
| A s44 | 28 | 75.23（ep2.8） | 75.09 | 71.78 / 74.64 / 75.09 | 1.624 | — |
| B s42 | 24 | 76.62（ep2.4） | 76.61 | 71.10 / 75.79 / 76.61 | 1.549 | 98.32 |
| B s43 | 27 | 76.58（ep3.0） | 76.58 | 72.30 / 76.44 / 76.58 | 1.562 | 98.19 |
| B s44 | 29 | 76.78（ep2.8） | 76.72 | 71.68 / 76.22 / 76.72 | 1.545 | 98.42 |
| **A 平均** | | **75.29** | 75.24 | | | |
| **B 平均** | | **76.66** | 76.64 | | | |

B − A：best +1.54 / +1.03 / +1.54（平均 **+1.37**），final +1.53 / +1.03 / +1.62（平均 +1.40）。

## 換評估方式（best checkpoint）

`scripts/evaluate_video.py`：每支測試影片切成不重疊的 32-frame clips（共 19924 個，3782 支影片），video-level 為各 clip 的 softmax 平均後取最大類別。信賴區間對 707 個影片群組做 bootstrap，已先對 3 個 seed 取平均，只反映測試影片的抽樣誤差。

| Run | 不重疊 clips | Video-level | 中央 clip |
|---|---|---|---|
| A s42 / s43 / s44 | 73.44 / 74.13 / 73.80 | 75.01 / 75.57 / 75.33 | 73.03 / 73.88 / 73.80 |
| B s42 / s43 / s44 | 74.93 / 74.72 / 74.95 | 75.99 / 75.94 / 76.63 | 73.64 / 73.16 / 73.77 |
| B − A（各 seed） | +1.49 / +0.59 / +1.15 | +0.98 / +0.37 / +1.30 | +0.61 / −0.72 / −0.03 |
| **B − A 平均** | **+1.08** | **+0.88** | **−0.05** |
| 95% CI | +0.02 ～ +2.16 | −0.27 ～ +2.02 | 未計算 |

- `val_acc` 以 clip 計分，較長的影片佔較多權重，可能放大差距。
- Table 7e 在同一評估下（seed 42）：A 75.01、C 73.59，A − C = +1.43，95% CI −0.18 ～ +3.06，方向仍為正。

## 限制

- 所有 run 的 head 用同一份隨機初始值，seed 只改變資料順序、augmentation 與 dropout，seed 間變動可能被低估。
- Best checkpoint 以 test split 的 `val_acc` 選出；兩個 arm 作法相同，但絕對值略為樂觀。
- Log 中兩個 `DataLoader worker ... Aborted` 與 B7 相同，發生在訓練開始前的 worker 關閉階段；四個 run 都完成 3 epochs。

## 產出位置

- Best：`logs/TubeViT/version_{26,27,28,29}/checkpoints/best-*.ckpt`；final：`models/b8_{a_video_only,b_joint}_s{43,44}.ckpt`

## 時間順序測試（2026-12-28）

用 `evaluate_video.py --frame-order` 改變輸入 clip 的 frame 順序，重新評估既有 best checkpoint，不重新訓練。數字為 video-level 準確率與正常輸入的差距（pt），3 個 seed 平均，括號為 95% CI（同上，對影片群組 bootstrap）。

| Arm | 正常（3 個 seed） | 隨機打亂 | 倒放 | 靜止（重複中間 frame） |
|---|---|---|---|---|
| A（learned pos） | 75.01 / 75.57 / 75.33 | −0.24 [−0.79, +0.31] | −0.14 [−0.65, +0.38] | **−2.27** [−3.14, −1.41] |
| B（joint，learned pos） | 75.99 / 75.94 / 76.63 | +0.08 [−0.47, +0.62] | +0.19 [−0.33, +0.71] | **−1.91** [−2.59, −1.22] |
| B3 A（fixed sincos，有時間位置） | 58.99 / 59.76 / 59.68 | +0.09 [−0.40, +0.60] | −0.39 [−0.87, +0.09] | 未測 |

- **模型沒有用到時間順序**：事先訂的判準是打亂與倒放都在 ±1 pt 內，三組都符合。
- 多張 frame 相對單張約有 2 pt 的幫助，來自看到更多畫面，而不是先後順序。
- B3 A 有 temporal sincos，同樣不受順序影響，因此在 UCF101 上加入時間位置大概沒有幫助，不另外訓練驗證。
- 較可能的原因是 UCF101 多半能從場景與物件辨認動作；未直接驗證，也可能與 ImageNet 初始化或訓練長度有關。
- **對 Table 5 / 7e 的影響**：結果仍有效，但比較的主要是畫面辨識能力，不能用來說明 tube tokenizer 的動作建模能力。

原始輸出：`logs/b8_frame_order.log`、`logs/b3_frame_order.log`（未納入版本控制）。

## 下一步

UCF101 階段收尾。要驗證影片（動作）能力，應改用依賴動作順序的資料集，例如論文也用過的 Something-Something V2：先跑 Arm A 並重做打亂測試，確認該資料集測得到時間能力，再比較 position embedding、joint training 與 kernel。
