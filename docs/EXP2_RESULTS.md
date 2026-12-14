# EXP2 結果 — B2 乾淨 ablation（第一輪，seed 42）

設定見 `EXP.md`。數值取自 `logs/TubeViT/version_{8,9,10}` 的 TensorBoard 事件檔；val 每 0.2 epoch 一次，「ep N」取第 N 個 epoch 末的那一點。

## 主表

| Arm | seed | TB ver | best val_acc | final val_acc | val_acc@ep3 | notes |
|-----|------|--------|--------------|---------------|-------------|-------|
| A（video-only, independent） | 42 | 8  | 28.40（ep5, step 1832） | 27.75 | 27.47 | ep4 後平原、緩降 |
| B（joint, independent）      | 42 | 10 | 30.02（ep8, step 3351） | 30.02 | 23.70 | 前期較慢，ep6 起反超；`val_img_acc` best 61.94 / final 61.89 |
| C（video-only, interpolated）| 42 | 9  | 30.02（ep7, step 2520） | 29.42 | 26.35 | |

各 epoch 末 `val_acc`（%）：

| Arm | ep1 | ep2 | ep3 | ep4 | ep5 | ep6 | ep7 | ep8 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| A | 15.53 | 23.42 | 27.47 | 28.34 | 28.18 | 27.61 | 27.52 | 27.75 |
| B | 13.72 | 20.00 | 23.70 | 27.75 | 28.31 | 29.87 | 29.84 | 30.02 |
| C | 16.91 | 25.59 | 26.35 | 28.91 | 28.48 | 29.08 | 29.58 | 29.42 |
| B `val_img_acc` | 32.23 | 50.92 | 54.18 | 59.24 | 58.63 | 60.90 | 61.38 | 61.89 |

## 判定（依 EXP.md §6）

- **Table 5（B − A，best）：+1.62 pt → 形式上 ✅**。
- **Table 7e（A − C，best）：−1.62 pt（C > A）→ ❌**，與論文方向相反。|A−C| ≥ 1.5，依 §5 不觸發加跑 seed。
- **Sanity：未通過**。
  - val_acc@ep8 ≥ 30%：A 27.75 ❌、C 29.42 ❌、B 30.02 ✅（擦邊）。
  - B `val_img_acc` ≥ 70%：61.89 ❌（B1 v7 為 73.4%）。
  - train_loss 下降、無 NaN/Inf：✅。LR schedule 正常（峰值 4.95e-5，ep8 降至 ~2e-6）。

**結論：sanity 未過，Table 5 / 7e 的結論不成立。** 三組的絕對水準（28–30%）比 B1 v7（37.6%）低約 8 pt，且遠低於 ImageNet 預訓練 ViT-B 在 UCF101 應有的水準；arm 間 ±1.6 pt 的差距建立在一個不健康的 baseline 上，不足以判斷 joint training 或 kernel 共享的效果。

## 觀察

- **過擬合**：A 的 val_acc 在 ep4 就達到平原，train_loss 仍持續下降（每 epoch 平均 4.17 → 1.70，含 label smoothing 0.1），val_loss 在 ep4 末觸底（3.37）後回升。
- **B1 → B2 退步約 8 pt**：兩者差在 label smoothing（0 → 0.1）、訓練長度 / LR schedule、checkpoint 政策等，B2 內部的單一變因控制無法解釋這個落差。
- **影像分支偏弱**：B 的 Imagenette val 只到 62%，再次指向 tube tokenizer 沒有完整承接預訓練特徵（EXP.md §9 已記錄）。
- `val_f1` 與 `val_acc` 完全相同（torchmetrics 預設 micro average），目前不提供額外資訊。

## 產出位置

- 最終權重（epoch 8 末，`trainer.save_checkpoint`）：`models/b2_{a_video_only,b_joint,c_interpolated}.ckpt`。
- Best 權重（monitor `val_acc`）：`logs/TubeViT/version_{8,9,10}/checkpoints/best-*.ckpt`。A 的 best（ep5）≠ final，評估時要指定 best。
- `checkpoints/last{,-v1,-v2}.ckpt`：2026-07-14 16:24 那一輪 `--fast-dev-run` 預跑產生的 1-step 權重，沒有實驗價值。
- `logs/TubeViT/version_11`：2026-10-13 依 `train.sh` 的 B1 設定（20 epochs、無 label smoothing）啟動，跑到 step 49 就中斷，沒有 val 點，與 B2 無關。

## 根因（2026-12-14 追查）

B2 偏低的主因是預訓練特徵在 tokenizer 這一層就被破壞了，不是訓練設定的問題。encoder 權重本身都有正確載入。

驗證方式：把 Imagenette 圖片複製成靜態影片，送進 TubeViT 的 tokenizer + pos_embedding，再用原版 ViT-B/16 的 CLS token、encoder 和 ImageNet head 做 zero-shot（10 類，每類 30 張）。

| 情境 | zero-shot |
|---|---|
| 原版 ViT-B/16 | 100% |
| 原版 patch token + TubeViT 的 sincos pos | 22% |
| B2 用的權重檔（539 個 tube token + sincos pos） | 10%（等於隨機猜） |
| 修正後的 independent 權重檔 | 83.7% |
| 修正後的 interpolated 權重檔 | 77.7% |

1. **sincos 位置編碼的數值大小錯誤**：每個 token 的 norm 約 19.6，預訓練學習式 pos embedding 約 1.4，tube token 約 0.4–1.2。位置訊號壓過內容，encoder 等於只看到位置。
2. **kernel 推算的強度錯誤**：空間縮小時沒乘回面積比，時間方向一律除以 8 而不是除以實際的 kt，導致各 tube 的響應只有原本 patch 的 1/13–1/5。另外預訓練的 `conv_proj.bias` 被丟掉了。

修正已在 `scripts/convert_vit_weight.py`（`inflate_patch_kernel`、bias 沿用、pos 縮放）和 `tubevit/model.py`（interpolated 模式 runtime resize 補上體積比）完成，三個 `.pt` 權重檔都已重建。

影響：
- **B2 三組（含 B1）的數字都建立在這個 bug 上，Table 5 / 7e 需要用新權重重跑。**
- interpolated 模式的 forward 改了，`models/b2_c_interpolated.ckpt` 用現在的 code 評估，結果不會跟訓練時一致。
- EXP.md §4 說「C 的 step-0 tokenizer 輸出與 A 實質等價」並不精確：修正後 A/C 在 step 0 的 zero-shot 是 83.7% / 77.7%。這個差距屬於共用 kernel 這個 treatment 本身。
