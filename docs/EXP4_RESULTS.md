# EXP4 結果 — B4：訓練 `image_head` 後重跑 Arm B（seed 42）

B4 = B3 Arm B 的 recipe 原封不動，唯一的程式差異是 optimizer 改收 `self.parameters()`。先前只收 `self.model.parameters()`，joint training 的 `image_head` 不在其中，一直停在隨機初始值。Arm A/C 沒有 `image_head`，不受影響，沿用 `docs/EXP3_RESULTS.md`。

- 執行：`TAG=b4 ARMS=B bash scripts/run_b3.sh`（基於 commit `0ffaf7e` 加上本次修改，2026-12-22 10:43 → 21:11，10.5 h）
- 數值取自 `logs/TubeViT/version_20`（B4）與 `version_15`（B3 B）；val 每 0.2 epoch 一次。

## 結論

1. **修復沒有提升表現。** best `val_acc` 61.89，比 B3 B 的 64.25 低 2.37 pt；`val_img_acc` 幾乎不變（+0.20）。
2. **不能據此說修復有害。** 差距落在事先訂的 1–3 pt 灰色區間（需加跑 seed 才能判定），而且只有單一 seed。
3. **Table 5 方向仍成立：** B4 B − A（seed 42，57.81）= +4.08 pt，超過 3 pt 門檻；B3 為 +6.44。Table 5 之後引用 B4 的數字。
4. 修復保留：它修正的是程式錯誤，與分數高低無關。

## 數據

| 指標 | B3 B | B4 B | 差距 |
|---|---|---|---|
| best `val_acc` | 64.25（ep5.0） | 61.89（ep6.6） | −2.37 |
| final `val_acc` | 63.11 | 61.62 | −1.49 |
| 最低 `val_loss` | 2.127（ep1.8） | 2.153（ep1.8） | +0.026 |
| best `val_img_acc` | 95.04（ep6.8） | 95.24（ep7.2） | +0.20 |

各 epoch 末（%）：

| | ep1 | ep2 | ep3 | ep4 | ep5 | ep6 | ep7 | ep8 |
|---|---|---|---|---|---|---|---|---|
| B3 `val_acc` | 52.83 | 59.22 | 61.31 | 62.34 | 64.25 | 63.17 | 63.27 | 63.11 |
| B4 `val_acc` | 50.82 | 59.30 | 59.92 | 60.60 | 61.73 | 61.53 | 61.84 | 61.62 |
| B4 − B3 | −2.02 | +0.08 | −1.39 | −1.75 | −2.53 | −1.64 | −1.43 | −1.49 |
| B3 `val_img_acc` | 92.34 | 93.46 | 93.28 | 93.56 | 94.60 | 94.70 | 94.86 | 94.86 |
| B4 `val_img_acc` | 91.17 | 92.62 | 92.90 | 93.33 | 94.81 | 95.14 | 94.93 | 95.14 |

40 個驗證點有 39 個 B4 低於 B3；同一次訓練的驗證點彼此相關，不能當成 40 次獨立比較。

## 限制

- `convert_vit_weight.py` 沒有固定 seed，video head 與 attention pooling 的隨機初始值每次轉檔都不同。B3 seed 42 用的權重檔已被 seed 43/44 的加跑覆蓋，B4 無法使用相同起點。

## 凍結特徵 probe（2026-12-22）

每支影片取中央 32-frame clip，UCF101 split 1（train 9537 / test 3783，1 支無法解碼），特徵標準化後訓練線性分類器。取三個正則化強度中 test 最佳者，單次結果；腳本是臨時檔，未保留。

| 模型 | test acc |
|---|---|
| 原版 ViT-B/16，4 frames，CLS | 80.62 |
| B3 初始權重（sincos pos），token-mean | 50.11 |
| 同上，加 CLS token | 52.91 |
| 改用 ViT learned pos（依 token 物理中心取樣）+ CLS，token-mean | 67.50 |
| 同上，取 CLS | 75.41 |
| 參考：B3 fine-tuned A / B / C（seed 42 best） | 57.06 / 62.98 / 54.65 |

fine-tune 後仍低於凍結的原版 ViT-B，而只換 position embedding 就有大幅差距，因此下一步以 Arm A 測 learned pos。

## 產出位置

- best：`logs/TubeViT/version_20/checkpoints/best-epoch=6-step=2764.ckpt`；final：`models/b4_b_joint.ckpt`
