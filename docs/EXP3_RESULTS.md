# EXP3 結果 — B3：修正 tokenizer 初始化後重跑 B2（seed 42；A/C 另加 seed 43、44）

B3 = B2 的 recipe 與三個 arm（`EXP.md` §2/§3）原封不動，唯一差別是權重檔改用 PR #28 修正後的 `scripts/convert_vit_weight.py` 重建（sincos pos 縮放、kernel 面積/時間比例、沿用 `conv_proj.bias`；根因見 `docs/EXP2_RESULTS.md`「根因」）。

- 執行：`bash scripts/run_b3.sh`（commit `f51a81f`，2026-12-14 11:39 → 2026-12-15 18:09，共 30.5 h，A → C → B）
- 數值取自 `logs/TubeViT/version_{13,14,15}` 的 TensorBoard 事件檔；val 每 0.2 epoch 一次，「ep N」取第 N 個 epoch 末的那一點。
- 加跑 seed：`SEEDS="43 44" ARMS="A C" bash scripts/run_b3.sh`（commit `c53b16a` 加上 seed 參數修改，2026-12-16 09:18 → 2026-12-18 01:30，共 40.2 h），`version_{16,17,18,19}` = A43、C43、A44、C44。
- B2 對照：`version_{8,9,10}`。`version_12` 是開跑前在 main 上的 15 分鐘 smoke run（只有一個 val 點），不列入。

## 結論

1. **修正有效，且是 B2 偏低的主因。** 三組 best val_acc 從 28–30% 提升到 55–64%（+25–34 pt）；B 的 Imagenette `val_img_acc` 從 61.9% 到 95.0%。sanity 全數通過。
2. **Table 5（joint > video-only）：✅。** B − A = +6.44 pt（best），每個 epoch 末都是 B 領先。
3. **Table 7e（independent > interpolated）：方向 ✅（3/3 seeds），幅度大於論文。** 3-seed best 平均 A 57.99 vs C 54.28，A − C = +3.72 pt（各 seed +2.41 / +4.79 / +3.95）；final +2.46 pt。24 個（seed × epoch 末）比較中 A 全部 ≥ C。seed 42 的差距收斂到 +0.4 是 C42 偏高（C 三個 seed 中最高），不是常態。幅度超出準則上限 2.0，見判定。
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

## Table 7e：3 seeds（A vs C）

| Run | TB ver | best val_acc | ep 末最佳 | final val_acc | val_loss min |
|-----|--------|--------------|-----------|---------------|--------------|
| A s42 | 13 | 57.81 | 56.28 | 55.48 | 2.32 |
| A s43 | 16 | 58.28 | 57.68 | 56.61 | 2.26 |
| A s44 | 18 | 57.90 | 57.47 | 56.09 | 2.30 |
| C s42 | 14 | 55.40 | 55.40 | 55.10 | 2.48 |
| C s43 | 17 | 53.48 | 52.74 | 52.66 | 2.49 |
| C s44 | 19 | 53.95 | 53.06 | 53.04 | 2.53 |
| **A mean [range]** | | **57.99** [57.81, 58.28] | 57.14 [56.28, 57.68] | 56.06 [55.48, 56.61] | |
| **C mean [range]** | | **54.28** [53.48, 55.40] | 53.73 [52.74, 55.40] | 53.60 [52.66, 55.10] | |
| **A − C mean（各 seed）** | | **+3.72**（+2.41, +4.79, +3.95） | +3.41（+0.89, +4.94, +4.41） | +2.46（+0.38, +3.96, +3.05） | |

各 epoch 末 A − C（pt）：

| seed | ep1 | ep2 | ep3 | ep4 | ep5 | ep6 | ep7 | ep8 |
|------|-----|-----|-----|-----|-----|-----|-----|-----|
| 42 | +3.73 | +2.93 | +3.64 | +1.21 | +0.88 | +0.68 | +0.13 | +0.38 |
| 43 | +5.61 | +3.61 | +4.79 | +1.91 | +4.80 | +4.94 | +3.68 | +3.96 |
| 44 | +5.30 | +7.91 | +4.73 | +4.88 | +1.96 | +3.45 | +2.80 | +3.05 |
| mean | +4.88 | +4.82 | +4.39 | +2.66 | +2.55 | +3.02 | +2.20 | +2.46 |

- **seed noise：** A 的 best 範圍 0.47 pt，C 為 1.92 pt；A − C 的 seed 間標準差 1.2 pt（best）。差距平均 +3.7 pt 約為標準差的 3 倍，方向可信。
- C 的 val_loss min 三個 seed 都高於 A（2.48–2.53 vs 2.26–2.32），與 val_acc 一致。
- ep1 末 C 三個 seed 幾乎相同（46.14 / 46.33 / 46.48），差異在之後的訓練中拉開；A 則是 ep1 就領先約 5 pt，對應 step-0 zero-shot 的 6 pt 差距（A 83.7% / C 77.7%）。

## 判定（依 EXP.md §5/§6）

- **Sanity：✅ 通過。**
  - train_loss 下降、無 NaN/Inf：✅。LR schedule 與 B2 逐點相同（峰值 4.95e-5，ep8 約 2.2e-6）。
  - val_acc@ep8 ≥ 30%：A 55.48、B 63.11、C 55.10，全數 ✅。
  - B `val_img_acc` ≥ 70%：94.86 ✅。
- **Table 5（B − A，best）：+6.44 pt → ✅。** final 差 +7.63 pt。依 §5，差距 ≥ 3 pt 可單 seed 下結論。
  - 已知的 treatment 固有差異（§4）：B 每 epoch 多約 9.7% 的 optimizer steps（含 Imagenette 影像），比較基準是相同 video epochs。+6–8 pt 遠大於這個量能解釋的範圍。
- **Table 7e（A − C，3-seed best 平均）：+3.72 pt → 方向 ✅，幅度超出 ✅ 區間 [0.3, 2.0] 的上限（§6 判定表未涵蓋「方向對但過大」）。**
  - 方向：3/3 seeds、24/24 個 epoch 末都是 A ≥ C，val_loss 也一致。independent kernels 優於 interpolated 的結論成立。
  - 幅度：比論文的 0.7 pt 大約 5 倍。最可能的原因是 init：interpolated 只從 `kernel_sizes[0]` 的單一 kernel 執行期 resize，zero-shot 就低 6 pt；本 recipe 只有約 3k optimizer steps 且 ep2 就進入平原，這個起點差距沒有被訓練追平。論文從頭以大規模資料訓練，init 的影響應小得多。因此這是「本設定下的結果」，不宜直接當成對論文數字的重現。
  - 單 seed 42 的 best 差 +2.41 中有一部分來自 A 單點高峰；加跑後 3-seed 的 ep 末最佳值差距仍有 +3.41，結論不依賴單點。

## 觀察

- **起點決定了大半結果。** ep1 末 A 就有 49.9%，比 B2 A 整輪最佳高 21 pt。B2 的問題不在訓練設定，而在預訓練特徵沒傳進 encoder。
- **平原與記憶化。** A/C 的 train_acc 在 ep3 就到 93–98%，epoch 平均 train_loss 降到 0.85–0.84，接近 label smoothing 0.1、101 類下 cross-entropy 的理論下限約 0.78。val_loss 在 ep1–2 觸底後回升，val_acc 持平。`-s 16` 讓相鄰 clip 有一半重疊，約 9.5k 支訓練影片切成約 97k 個 clip，模型兩個 epoch 就看過足夠多的重複內容。
  - train_loss/train_acc 是每 50 step 記一次的單一 batch（8 個樣本），上述 epoch 平均只是粗略值。
- **joint training 同時有正則化效果。** B 的 val_acc 一直爬到 ep5 才停，val_loss 全程最低且回升幅度最小（+0.08，A 為 +0.28）。
- **影像分支已承接預訓練特徵。** `val_img_acc` 在第一個 epoch 就到 92%，接近預訓練 ViT-B 在 Imagenette 的應有水準；B2 只有 62%。
- **val_loss 與 val_acc 背離**（val_loss 回升、val_acc 持平）：模型對答錯的樣本越來越有信心，屬過擬合的典型型態，也再次說明 checkpoint 以 `val_acc` 選取是對的。

## 下一步（建議）

1. ~~Table 7e 加跑 seed 43、44~~：已完成（見「Table 7e：3 seeds」）。方向確認，不需再加 seed。
2. **Table 5 不需要加跑**，結論在單 seed 下已穩定。
3. **（可選）釐清 7e 的幅度是否來自 init。** 若要驗證：C 改用與 A 相同 init 的 kernel（例如把 A 的 `kernel_sizes[0]` kernel 當共享 kernel，或拉長訓練）再比；但這屬於延伸問題，不影響「方向符合論文」的結論。
4. **（可選）處理平原。** 若要提升絕對水準而不只是比 trend：`-s 32`（不重疊 clip）、更強 augmentation 或更短的訓練（2–3 epoch 已達平原，可省 60% 算力）。這會改 recipe，需整組重跑，與 Table 5/7e 的驗證目標無關，建議另開實驗。
5. `scripts/evaluate.py` 的 top-5 / AUROC / confusion matrix 本輪未跑。它預設 `-s 32`，clip 集合和訓練時的 val 不同，數字不能直接對照本表；有需要再補。

## 產出位置

- 執行腳本：`scripts/run_b3.sh`（自我 detach；log `logs/b3_experiment.log`）。
- 權重檔：`weights_b3_{independent,interpolated}.pt`（由 commit `f51a81f` 的 `convert_vit_weight.py` 產生）。
- 最終權重（epoch 8 末）：`models/b3_{a_video_only,b_joint,c_interpolated}.ckpt`（seed 42）、`models/b3_{a_video_only,c_interpolated}_s{43,44}.ckpt`。
- Best 權重（monitor `val_acc`）：
  - A：`logs/TubeViT/version_13/checkpoints/best-epoch=5-step=2062.ckpt`
  - B：`logs/TubeViT/version_15/checkpoints/best-epoch=4-step=2094.ckpt`
  - C：`logs/TubeViT/version_14/checkpoints/best-epoch=4-step=1910.ckpt`
  - A s43 / C s43：`version_16/checkpoints/best-epoch=4-step=1833.ckpt` / `version_17/checkpoints/best-epoch=4-step=1604.ckpt`
  - A s44 / C s44：`version_18/checkpoints/best-epoch=4-step=1604.ckpt` / `version_19/checkpoints/best-epoch=5-step=2062.ckpt`
- 所有 run 的 best ≠ final，評估時要指定 best。
