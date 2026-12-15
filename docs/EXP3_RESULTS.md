# EXP3 結果 — B3：修正 tokenizer 初始化後重跑 B2（seed 42）

B3 = B2 的 recipe 與三個 arm（`EXP.md` §2/§3）原封不動，唯一差別是權重檔改用 PR #28 修正後的 `scripts/convert_vit_weight.py` 重建（sincos pos 縮放、kernel 面積/時間比例、沿用 `conv_proj.bias`；根因見 `docs/EXP2_RESULTS.md`「根因」）。

- 執行：`bash scripts/run_b3.sh`（commit `f51a81f`，2026-12-14 11:39 → 2026-12-15 18:09，共 30.5 h，A → C → B）
- 數值取自 `logs/TubeViT/version_{13,14,15}` 的 TensorBoard 事件檔；val 每 0.2 epoch 一次，「ep N」取第 N 個 epoch 末的那一點。
- B2 對照：`version_{8,9,10}`。`version_12` 是開跑前在 main 上的 15 分鐘 smoke run（只有一個 val 點），不列入。

## 結論

1. **修正有效，且是 B2 偏低的主因。** 三組 best val_acc 從 28–30% 提升到 55–64%（+25–34 pt）；B 的 Imagenette `val_img_acc` 從 61.9% 到 95.0%。sanity 全數通過。
2. **Table 5（joint > video-only）：✅。** B − A = +6.44 pt（best），每個 epoch 末都是 B 領先。
3. **Table 7e（independent > interpolated）：方向符合，幅度不穩。** A 在 8 個 epoch 末全部領先 C，但差距從 ep1 的 +3.7 pt 收斂到 ep8 的 +0.4 pt；best 差距 +2.41 pt 超出準則上限 2.0，且有一部分來自 A 單點的高峰。
4. **三組都在 ep2 前後進入平原、train 近乎背下訓練集。** 這是 recipe 的共同限制，不影響 arm 間比較，但會限制絕對水準。

## 主表

| Arm | seed | TB ver | best val_acc | final val_acc | val_acc@ep3 | B2 best | notes |
|-----|------|--------|--------------|---------------|-------------|---------|-------|
| A（video-only, independent） | 42 | 13 | **57.81**（ep6 中段, step 2062） | 55.48 | 55.73 | 28.40 | ep2 起平原 |
| B（joint, independent）      | 42 | 15 | **64.25**（ep5 末, step 2094）   | 63.11 | 61.31 | 30.02 | `val_img_acc` best 95.04 / final 94.86 |
| C（video-only, interpolated）| 42 | 14 | **55.40**（ep5 末, step 1909）   | 55.10 | 52.09 | 30.02 | |

各 epoch 末 `val_acc`（%）：

| Arm | ep1 | ep2 | ep3 | ep4 | ep5 | ep6 | ep7 | ep8 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| A | 49.87 | 54.31 | 55.73 | 55.60 | 56.28 | 55.43 | 55.16 | 55.48 |
| B | 52.83 | 59.22 | 61.31 | 62.34 | 64.25 | 63.17 | 63.27 | 63.11 |
| C | 46.14 | 51.38 | 52.09 | 54.39 | 55.40 | 54.75 | 55.03 | 55.10 |
| A − C | +3.73 | +2.93 | +3.64 | +1.21 | +0.88 | +0.68 | +0.13 | +0.38 |
| B − A | +2.96 | +4.91 | +5.58 | +6.74 | +7.97 | +7.74 | +8.11 | +7.63 |
| B `val_img_acc` | 92.34 | 93.46 | 93.28 | 93.56 | 94.60 | 94.70 | 94.86 | 94.86 |

各 epoch 末 `val_loss`：

| Arm | min（位置） | ep1 | ep2 | ep4 | ep8 |
|-----|-------------|-----|-----|-----|-----|
| A | 2.319（ep1.2） | 2.383 | 2.386 | 2.535 | 2.603 |
| B | 2.127（ep1.8） | 2.278 | 2.128 | 2.182 | 2.203 |
| C | 2.478（ep1.2） | 2.620 | 2.599 | 2.611 | 2.646 |

## 判定（依 EXP.md §5/§6）

- **Sanity：✅ 通過。**
  - train_loss 下降、無 NaN/Inf：✅。LR schedule 與 B2 逐點相同（峰值 4.95e-5，ep8 約 2.2e-6）。
  - val_acc@ep8 ≥ 30%：A 55.48、B 63.11、C 55.10，全數 ✅。
  - B `val_img_acc` ≥ 70%：94.86 ✅。
- **Table 5（B − A，best）：+6.44 pt → ✅。** final 差 +7.63 pt。依 §5，差距 ≥ 3 pt 可單 seed 下結論。
  - 已知的 treatment 固有差異（§4）：B 每 epoch 多約 9.7% 的 optimizer steps（含 Imagenette 影像），比較基準是相同 video epochs。+6–8 pt 遠大於這個量能解釋的範圍。
- **Table 7e（A − C，best）：+2.41 pt → 方向 ✅，但超出 ✅ 區間 [0.3, 2.0] 的上限，§6 判定表沒有涵蓋。**
  - 支持方向的證據：8 個 epoch 末 A 全部 ≥ C，val_loss 也是 A 全程低於 C。
  - 不支持幅度的證據：差距隨訓練收斂（ep1 +3.7 → ep8 +0.4）；A 的 best 57.81 是單點高峰（前後兩點 56.60 / 55.80），換成 ep 末最佳值比較只差 +0.88（56.28 vs 55.40）。
  - 早期差距有一部分是初始化本身：修正後 step-0 zero-shot 為 A 83.7% / C 77.7%（`docs/EXP2_RESULTS.md`）。
  - 依 §5 規則，|A − C| = 2.41 ≥ 1.5 不觸發加跑 seed。但規則的前提（大差距 = 訊號明確）在這裡不成立，見「下一步」。

## 觀察

- **起點決定了大半結果。** ep1 末 A 就有 49.9%，比 B2 A 整輪最佳高 21 pt。B2 的問題不在訓練設定，而在預訓練特徵沒傳進 encoder。
- **平原與記憶化。** A/C 的 train_acc 在 ep3 就到 93–98%，epoch 平均 train_loss 降到 0.85–0.84，接近 label smoothing 0.1、101 類下 cross-entropy 的理論下限約 0.78。val_loss 在 ep1–2 觸底後回升，val_acc 持平。`-s 16` 讓相鄰 clip 有一半重疊，約 9.5k 支訓練影片切成約 97k 個 clip，模型兩個 epoch 就看過足夠多的重複內容。
  - train_loss/train_acc 是每 50 step 記一次的單一 batch（8 個樣本），上述 epoch 平均只是粗略值。
- **joint training 同時有正則化效果。** B 的 val_acc 一直爬到 ep5 才停，val_loss 全程最低且回升幅度最小（+0.08，A 為 +0.28）。
- **影像分支已承接預訓練特徵。** `val_img_acc` 在第一個 epoch 就到 92%，接近預訓練 ViT-B 在 Imagenette 的應有水準；B2 只有 62%。
- **val_loss 與 val_acc 背離**（val_loss 回升、val_acc 持平）：模型對答錯的樣本越來越有信心，屬過擬合的典型型態，也再次說明 checkpoint 以 `val_acc` 選取是對的。

## 下一步（建議）

1. **Table 7e 加跑 seed 43、44（A、C 各 2 runs，約 40 h）。** 理由：B3 的 best 差距由單點高峰主導，epoch 末差距只有 +0.4–0.9 pt，正好落在論文差距（0.7 pt）與 seed noise 的量級。`run_b3.sh` 加一個 seed 參數即可。
2. **Table 5 不需要加跑**，結論在單 seed 下已穩定。
3. **（可選）處理平原。** 若要提升絕對水準而不只是比 trend：`-s 32`（不重疊 clip）、更強 augmentation 或更短的訓練（2–3 epoch 已達平原，可省 60% 算力）。這會改 recipe，需整組重跑，與 Table 5/7e 的驗證目標無關，建議另開實驗。
4. `scripts/evaluate.py` 的 top-5 / AUROC / confusion matrix 本輪未跑。它預設 `-s 32`，clip 集合和訓練時的 val 不同，數字不能直接對照本表；有需要再補。

## 產出位置

- 執行腳本：`scripts/run_b3.sh`（自我 detach；log `logs/b3_experiment.log`）。
- 權重檔：`weights_b3_{independent,interpolated}.pt`（由 commit `f51a81f` 的 `convert_vit_weight.py` 產生）。
- 最終權重（epoch 8 末）：`models/b3_{a_video_only,b_joint,c_interpolated}.ckpt`。
- Best 權重（monitor `val_acc`）：
  - A：`logs/TubeViT/version_13/checkpoints/best-epoch=5-step=2062.ckpt`
  - B：`logs/TubeViT/version_15/checkpoints/best-epoch=4-step=2094.ckpt`
  - C：`logs/TubeViT/version_14/checkpoints/best-epoch=4-step=1910.ckpt`
- 三組 best ≠ final，評估時要指定 best。
