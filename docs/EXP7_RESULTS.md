# EXP7 結果 — B7：以 learned pos 重驗 Table 5 / 7e（seed 42）

## 結論

1. **Table 5（joint > video-only）：方向為正，尚未定論。** B − A = +1.54 pt（best `val_acc`），低於單 seed 定論所需的 3 pt；中央 clip 只差 +0.61 pt。需加跑 seed（B8）。
2. **Table 7e（independent > interpolated）：方向與論文、B3 一致。** A − C = +2.09 pt，仍大於論文的 0.7 pt。
3. 結論限於 learned pos、3 epochs、ImageNet ViT-B/16 初始化，不是論文的 fixed sincos 設定。

## 設定

三個 arm 都用 learned pos、LR 5e-5、3 epochs，其餘同 B5（見 `docs/EXP5_RESULTS.md`）。Arm A 直接使用 B6 的 control run。三組的 head 與 attention pooling 從同一份隨機初始值開始（`weights_b5_independent.pt`），C 與 A 的初始權重只差 tube kernel；B3 沒有做到這點。

執行：`scripts/run_b7.sh`，基於 commit `ca67bba`，2026-12-23 23:10 → 12-24 06:54，共 7.7 h。

## 數據

| Arm | TB ver | best `val_acc` | final `val_acc` | 中央 clip（best） | 中央 clip（final） | 最低 `val_loss` |
|---|---|---|---|---|---|---|
| A（video-only, independent） | 23 | 75.08（ep3.0） | 75.08 | 73.03 | 73.03 | 1.620（ep2.0） |
| B（joint, independent） | 24 | **76.62**（ep2.4） | 76.61 | 73.64 | 73.82 | 1.549（ep3.0） |
| C（video-only, interpolated） | 25 | 72.99（ep2.4） | 72.82 | 70.31 | 70.39 | 1.717（ep2.0） |

B 的 `val_img_acc`：best 98.32、final 98.17（B4 best 為 95.24）。

各 epoch 末 `val_acc`（%）：

| Arm | ep1 | ep2 | ep3 |
|---|---|---|---|
| A | 71.61 | 74.78 | 75.08 |
| B | 71.10 | 75.79 | 76.61 |
| C | 67.23 | 71.93 | 72.82 |

| 比較 | best | final | 中央 clip（best） | 先前（seed 42，best） |
|---|---|---|---|---|
| Table 5：B − A | +1.54 | +1.53 | +0.61 | +4.08（B4）、+6.44（B3，`image_head` 未訓練） |
| Table 7e：A − C | +2.09 | +2.26 | +2.72 | +2.41（B3；3-seed 平均 +3.72） |

## 判定與觀察

- **Table 5**：B 從 ep1.2 起的 10 個驗證點都領先 A，但同一次訓練的驗證點彼此相關，不能取代多個 seed。先前的大幅差距，可能有一部分是 joint training 在彌補不合的 position embedding；未驗證。
- **Table 7e**：差距 ≥ 1.5 pt，依 `EXP.md` §5 不加跑 seed；但略高於 §6 的 ✅ 區間上限 2.0。換 position embedding 後差距沒有明顯縮小，所以它不是幅度偏大的主因。C 只有一個 seed，幅度不精確。
- B 每 epoch 多約 9.7% 的 optimizer steps，屬於 joint training 的一部分（`EXP.md` §4）。
- B 的 log 有一個 `DataLoader worker ... Aborted`：發生在訓練開始前、`train.py` 取第一個 batch 檢查 shape 之後的 worker 關閉階段。三組都完成全部 steps，不影響結果。

## 下一步（B8）

A、B 加跑 seed 43、44，以 3 個 seed 的 best `val_acc` 判定 Table 5：

- 通過：3 個 seed 都是 B > A，且平均差距 ≥ 1.0 pt。
- 部分通過：平均差距在 0–1.0 pt，或 seed 間方向不一致。
- 不通過：平均 B ≤ A。

## 產出位置

- B：`logs/TubeViT/version_24/checkpoints/best-epoch=2-step=1005.ckpt`、`models/b7_b_joint.ckpt`
- C：`logs/TubeViT/version_25/checkpoints/best-epoch=2-step=916.ckpt`、`models/b7_c_interpolated.ckpt`
