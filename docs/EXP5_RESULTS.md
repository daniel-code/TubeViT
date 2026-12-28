# EXP5 結果 — B5：learned position embedding ablation 與凍結 backbone 實驗

## 結論

1. **Position embedding 是 B3 偏低的主因。** Arm A 只把 fixed sincos 換成 ViT learned pos，best `val_acc` 從 57.81 升到 73.75（+15.94 pt，seed 42）。
2. **未達事先訂的 75% 門檻**（epoch 末最佳 72.87），因此先不用這組設定重跑 B、C。
3. **在 learned pos 下，fine-tune backbone 幾乎沒有貢獻。** 同一批中央 clip 上，凍結 backbone + attention pooling head 為 69.6，B5 為 70.8。
4. **讀出方式也是瓶頸。** 凍結特徵改用 CLS 讀出為 74.3，高於 attention pooling 與 B5。
5. 這不代表 fixed sincos 不好：結論限於「ImageNet ViT-B/16 初始化、約 3k optimizer steps」。論文訓練 300k steps。Fixed sincos 仍是程式預設與論文對照組。

## B5：Arm A + learned pos（seed 42）

Recipe 與 B3 Arm A 相同，只換 position embedding。`convert_vit_weight.py --pos-embed learned` 把預訓練 ViT 的 14×14 learned pos 依每個 tube token 的物理空間中心做 bilinear 取樣。**只有空間位置，沒有時間位置**；仍是固定的 buffer，不參與訓練。

- 執行：`TAG=b5 POS_EMBED=learned ARMS=A bash scripts/run_b3.sh`（基於 commit `5d94256` 加上本次修改，2026-12-22 22:03 → 12-23 08:09，10.1 h）
- 數值取自 `logs/TubeViT/version_21`（B5）與 `version_13`（B3 A）；val 每 0.2 epoch 一次。

| 指標 | B3 A（fixed sincos） | B5 A（learned pos） | 差距 |
|---|---|---|---|
| best `val_acc` | 57.81（ep5.4） | 73.75（ep2.2） | +15.94 |
| epoch 末最佳 | 56.28 | 72.87 | +16.58 |
| final `val_acc` | 55.48 | 71.59 | +16.12 |
| 最低 `val_loss` | 2.319（ep1.2） | 1.651（ep1.6） | −0.668 |

各 epoch 末 `val_acc`（%）：

| | ep1 | ep2 | ep3 | ep4 | ep5 | ep6 | ep7 | ep8 |
|---|---|---|---|---|---|---|---|---|
| B3 A | 49.87 | 54.31 | 55.73 | 55.60 | 56.28 | 55.43 | 55.16 | 55.48 |
| B5 A | 71.25 | 72.87 | 72.34 | 70.83 | 71.82 | 71.55 | 71.68 | 71.59 |
| B5 − B3 | +21.38 | +18.56 | +16.60 | +15.23 | +15.53 | +16.13 | +16.52 | +16.12 |

- 單 seed 足以判定方向：差距遠大於 B3 Arm A 三個 seed 的 best 範圍（0.47 pt）。
- train acc 在 ep2 約 98%，`val_acc` 在 ep2.2 見頂後小幅下降，之後約 5 個 epoch 沒有幫助。

## 凍結 backbone，只訓練 head

UCF101 split 1（train 9537 / test 3783，1 支 test 影片無法解碼，不計），每支影片取中央 32-frame clip，無 augmentation。Tokenizer 與 encoder 凍結在初始權重，特徵標準化後以 AdamW 訓練 30 epochs（label smoothing 0.1）。LR 在訓練集中保留的影片群組（g22–25）上挑選，再以全部訓練集重訓；數字為 3 個 seed 的平均。

| 讀出方式 | fixed sincos | learned pos |
|---|---|---|
| Attention pooling + linear（即模型現有的 head） | 47.03 | 69.56 |
| Token-mean + linear | 47.49 | 67.30 |
| CLS + linear（序列加入 ViT 的 CLS token） | 51.47 | **74.31** |
| 參考：完整 fine-tune 的 best checkpoint，同一批 clip | 57.06（B3 A） | 70.76（B5） |

- Position embedding 的差距在 backbone 更新前就存在（attention pooling 下 +22.5 pt）。
- Fine-tune 相對凍結的增益：sincos +10.0 pt，learned +1.2 pt。
- 選出的 LR：attention pooling 0.03 / 0.01、token-mean 0.03 / 0.01、CLS 1e-3 / 3e-4（sincos / learned）。sincos token-mean 的保留集分數在 0.003–0.03 間幾乎相同，其中 0.003 的 test 為 49.22。

### 限制

- 每支影片只有一個 clip、沒有 augmentation，train acc 約 98–100%，凍結組可能被低估。
- 凍結與 fine-tune 的訓練資料量不同，1–2 pt 的差距不宜過度解讀。
- Fine-tune 的 best checkpoint 是以 test split 的 `val_acc` 選出，對 fine-tune 略為有利。
- 中央 clip 準確率與訓練時的 `val_acc`（全部 clip）不能直接相比。

## 更正

`docs/EXP4_RESULTS.md` 的「fine-tune 後仍低於凍結的原版 ViT-B」比較的是看 4 張完整 frame、以 CLS 讀出的原版 ViT（80.6），不是 TubeViT 自己的凍結特徵。以本文件的同條件比較為準：fine-tune 不低於自己的凍結 attention pooling head。

## 下一步（B6）

先訓練 head，再以小 LR fine-tune backbone，保留論文的 attention pooling。中央 clip 準確率 > 74.3 才代表 fine-tune 有實際貢獻；未超過則改測 CLS 讀出（偏離論文，列為 ablation）。

## 產出位置

- best：`logs/TubeViT/version_21/checkpoints/best-epoch=2-step=840.ckpt`；final：`models/b5_a_video_only.ckpt`
- `version_*/checkpoints/last.ckpt` 不是最終權重：它與 best 的權重相同（已在 B5 確認），取 final 要用 `models/`。
