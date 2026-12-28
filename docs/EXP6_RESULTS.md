# EXP6 結果 — B6：先訓練 head 再 fine-tune（Arm A + learned pos，seed 42）

## 結論

1. **先訓練 head 再以小 LR fine-tune 沒有幫助。** 中央 clip 準確率 71.26，低於對照組的 73.03，也未達事先訂的 74.3 門檻，不採用。
2. **3 epochs 不比 8 epochs 差。** 對照組 best `val_acc` 75.08，B5（8 epochs）為 73.75；時間從 10.1 h 降到 3.8 h。單一 seed，1–2 pt 的差距不算定論。
3. 對照組仍略低於凍結 backbone + CLS 讀出（74.31，見 `docs/EXP5_RESULTS.md`）。

## 設定

除下表外與 B5 相同（learned pos、`-s 16`、effective batch 256、warmup 200、dropout / label smoothing 0.1）。

| 組別 | Head 起點 | LR（整個模型） | Epochs | TB ver |
|---|---|---|---|---|
| head_first | 凍結 backbone 上訓練好（中央 clip 69.04） | 1e-5 | 3 | 22 |
| control | 隨機（與 B5 相同的權重檔） | 5e-5 | 3 | 23 |

```bash
python scripts/center_clip.py fit-head -r $DATA_ROOT/UCF-101 -a $DATA_ROOT/ucfTrainTestlist \
  -i weights_b5_independent.pt -o weights_b6_head_first.pt
setsid nohup bash scripts/run_b6.sh >logs/b6_experiment.log 2>&1 </dev/null &
```

執行：基於 commit `7721301`，2026-12-23 14:50 → 22:26，共 7.6 h。

## 數據

| 指標 | head_first | control | B5（8 epochs） |
|---|---|---|---|
| 中央 clip，best checkpoint | 71.26 | **73.03** | 70.76 |
| 中央 clip，final checkpoint | 71.21 | 73.03 | — |
| best `val_acc` | 73.08（ep2.4） | **75.08**（ep3.0） | 73.75（ep2.2） |
| final `val_acc` | 72.79 | 75.08 | 71.59 |
| 最低 `val_loss` | 1.818（ep2.4） | **1.620**（ep2.0） | 1.651（ep1.6） |

各 epoch 末 `val_acc`（%）：

| | ep1 | ep2 | ep3 |
|---|---|---|---|
| head_first | 72.00 | 73.02 | 72.79 |
| control | 71.61 | 74.78 | 75.08 |
| B5 | 71.25 | 72.87 | 72.34 |

中央 clip 為每支測試影片一個 clip（3782 支），`val_acc` 為全部 clip，兩者不能直接相比。

## 觀察與限制

- head_first 的 train acc 從 ep1 就約 100%。可能是 head 已背下訓練集，backbone 得不到多少有用的梯度；未驗證。
- Head 起點與 LR 同時改變，無法分辨哪一項造成差距。
- control 的 best 就是最後一個驗證點，3 epochs 是否為最佳長度未測。

## 下一步（B7）

判準原訂未達 74.3 就改測 CLS 讀出。這裡改變順序：control 的 epoch 末 `val_acc` 為 75.08，達到最初為重跑 B、C 訂的 75 門檻（僅多 0.08 pt），而驗證 Table 5 / 7e 是主要目標。因此先以 control 設定重跑 B、C，CLS 讀出延後。

## 產出位置

- head_first：`logs/TubeViT/version_22/checkpoints/best-epoch=2-step=916.ckpt`、`models/b6_head_first.ckpt`
- control：`logs/TubeViT/version_23/checkpoints/best-epoch=2-step=1146.ckpt`、`models/b6_control.ckpt`
