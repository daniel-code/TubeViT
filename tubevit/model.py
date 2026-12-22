import math
from functools import partial
from typing import Any, Callable, List, Optional, Union

import lightning.pytorch as pl
import torch
from torch import Tensor, nn, optim
from torch.nn import functional as F
from torchmetrics.functional import accuracy, f1_score
from torchvision.models.vision_transformer import EncoderBlock
from typing_extensions import OrderedDict

from tubevit.positional_encoding import get_3d_sincos_pos_embed


def _cosine_with_warmup_lr_lambda(current_step: int, warmup_steps: int, total_steps: int) -> float:
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def _apply_s2d(x: Tensor, t_factor: int, s_factor: int) -> Tensor:
    """Fold temporal/spatial neighbours into channels (Space-to-Depth)."""
    if t_factor == 1 and s_factor == 1:
        return x
    N, d, T, H, W = x.shape
    if t_factor > 1:
        x = x.reshape(N, d, T // t_factor, t_factor, H, W)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(N, d * t_factor, T // t_factor, H, W)
    if s_factor > 1:
        N, d, T, H, W = x.shape
        x = x.reshape(N, d, T, H // s_factor, s_factor, W // s_factor, s_factor)
        x = x.permute(0, 1, 4, 6, 2, 3, 5).reshape(N, d * s_factor * s_factor, T, H // s_factor, W // s_factor)
    return x


class Encoder(nn.Module):
    """
    Transformer Model Encoder for sequence to sequence translation.
    Code from torch.
    Move pos_embedding to TubeViT
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        dropout: float,
        attention_dropout: float,
        norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        layers: OrderedDict[str, nn.Module] = OrderedDict()
        for i in range(num_layers):
            layers[f"encoder_layer_{i}"] = EncoderBlock(
                num_heads,
                hidden_dim,
                mlp_dim,
                dropout,
                attention_dropout,
                norm_layer,
            )
        self.layers = nn.Sequential(layers)
        self.ln = norm_layer(hidden_dim)

    def forward(self, x: Tensor):
        torch._assert(x.dim() == 3, f"Expected (batch_size, seq_length, hidden_dim) got {x.shape}")
        return self.ln(self.layers(self.dropout(x)))


class SparseTubesTokenizer(nn.Module):
    def __init__(
        self, hidden_dim, kernel_sizes, strides, offsets, interpolated_kernels: bool = False, s2d_factors=None
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.kernel_sizes = kernel_sizes
        self.strides = strides
        self.offsets = offsets
        self.interpolated_kernels = interpolated_kernels
        self.s2d_factors = s2d_factors if s2d_factors is not None else [(1, 1)] * len(kernel_sizes)

        if interpolated_kernels:
            # single shared kernel, trilinearly resized per tube at runtime (paper ablation, Table 7e)
            # S2D not supported for interpolated kernels; conv always outputs hidden_dim channels.
            self.conv_proj_weight = nn.Parameter(torch.empty((hidden_dim, 3, *kernel_sizes[0])).normal_())
            conv_out_dims = [hidden_dim] * len(kernel_sizes)
        else:
            # independent per-tube kernels (paper main results)
            # With S2D, each conv produces hidden_dim // (t_factor * s_factor²) channels;
            # S2D then folds those back up to hidden_dim.
            conv_out_dims = [hidden_dim // (tf * sf * sf) for tf, sf in self.s2d_factors]
            self.conv_proj_weights = nn.ParameterList(
                [nn.Parameter(torch.empty((conv_out_dims[i], 3, *k)).normal_()) for i, k in enumerate(kernel_sizes)]
            )
        self.conv_proj_biases = nn.ParameterList([nn.Parameter(torch.zeros(d)) for d in conv_out_dims])

    def forward(self, x: Tensor) -> Tensor:
        n, c, t, h, w = x.shape  # CTHW
        tubes = []
        for i in range(len(self.kernel_sizes)):
            tf, sf = self.s2d_factors[i]
            if self.interpolated_kernels:
                if i == 0:
                    weight = self.conv_proj_weight
                else:
                    # rescale by the volume ratio so the resized kernel keeps the base kernel's
                    # response to constant input (otherwise tube magnitudes drift by up to 2x)
                    weight = F.interpolate(self.conv_proj_weight, self.kernel_sizes[i], mode="trilinear") * (
                        math.prod(self.kernel_sizes[0]) / math.prod(self.kernel_sizes[i])
                    )
            else:
                weight = self.conv_proj_weights[i]

            tube = F.conv3d(
                x[:, :, self.offsets[i][0] :, self.offsets[i][1] :, self.offsets[i][2] :],
                weight,
                bias=self.conv_proj_biases[i],
                stride=self.strides[i],
            )

            if tf > 1 or sf > 1:
                tube = _apply_s2d(tube, tf, sf)

            tube = tube.reshape((n, self.hidden_dim, -1))
            tubes.append(tube)

        x = torch.cat(tubes, dim=-1)
        x = x.permute(0, 2, 1).contiguous()
        return x


class SelfAttentionPooling(nn.Module):
    """
    Implementation of SelfAttentionPooling
    Original Paper: Self-Attention Encoding and Pooling for Speaker Recognition
    https://arxiv.org/pdf/2008.01077v1.pdf

    code from https://gist.github.com/pohanchi/c77f6dbfbcbc21c5215acde4f62e4362
    """

    def __init__(self, input_dim):
        super(SelfAttentionPooling, self).__init__()
        self.W = nn.Linear(input_dim, 1)

    def forward(self, x):
        """
        input:
            batch_rep : size (N, T, H), N: batch size, T: sequence length, H: Hidden dimension

        attention_weight:
            att_w : size (N, T, 1)

        return:
            utter_rep: size (N, H)
        """

        # (N, T, H) -> (N, T) -> (N, T, 1)
        att_w = nn.functional.softmax(self.W(x).squeeze(dim=-1), dim=-1).unsqueeze(dim=-1)
        x = torch.sum(x * att_w, dim=1)
        return x


class TubeViT(nn.Module):
    def __init__(
        self,
        num_classes: int,
        video_shape: Union[List[int], Tensor],  # CTHW
        num_layers: int,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        representation_size=None,
        interpolated_kernels: bool = False,
        s2d_factors=None,
    ):
        super(TubeViT, self).__init__()
        self.video_shape = torch.as_tensor(video_shape)  # CTHW
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.kernel_sizes = (
            (8, 8, 8),
            (16, 4, 4),
            (4, 12, 12),
            (1, 16, 16),
        )

        self.strides = (
            (16, 32, 32),
            (6, 32, 32),
            (16, 32, 32),
            (32, 16, 16),
        )

        self.offsets = (
            (0, 0, 0),
            (4, 8, 8),
            (0, 16, 16),
            (0, 0, 0),
        )
        self.s2d_factors = s2d_factors if s2d_factors is not None else [(1, 1)] * len(self.kernel_sizes)
        self.sparse_tubes_tokenizer = SparseTubesTokenizer(
            self.hidden_dim,
            self.kernel_sizes,
            self.strides,
            self.offsets,
            interpolated_kernels=interpolated_kernels,
            s2d_factors=self.s2d_factors,
        )

        self.register_buffer("pos_embedding", self._generate_position_embedding())

        self.encoder = Encoder(
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_dim=self.hidden_dim,
            mlp_dim=mlp_dim,
            dropout=dropout,
            attention_dropout=attention_dropout,
        )

        self.attention_pooling = SelfAttentionPooling(self.hidden_dim)

        heads_layers: OrderedDict[str, nn.Module] = OrderedDict()
        if representation_size is None:
            heads_layers["head"] = nn.Linear(self.hidden_dim, self.num_classes)
        else:
            heads_layers["pre_logits"] = nn.Linear(self.hidden_dim, representation_size)
            heads_layers["act"] = nn.Tanh()
            heads_layers["head"] = nn.Linear(representation_size, self.num_classes)

        self.heads = nn.Sequential(heads_layers)

    def forward(self, x):
        x = self.sparse_tubes_tokenizer(x)

        x = x + self.pos_embedding

        x = self.encoder(x)

        # Attention pooling
        x = self.attention_pooling(x)

        x = self.heads(x)

        return x

    def encode(self, x: Tensor) -> Tensor:
        """Return pooled features before the classification head."""
        x = self.sparse_tubes_tokenizer(x)
        x = x + self.pos_embedding
        x = self.encoder(x)
        return self.attention_pooling(x)

    def _calc_conv_shape(self, kernel_size, stride, offset) -> Tensor:
        kernel_size = torch.as_tensor(kernel_size)
        stride = torch.as_tensor(stride)
        offset = torch.as_tensor(offset)
        return torch.floor(((self.video_shape[1:] - offset - kernel_size) / stride) + 1).long()

    def _generate_position_embedding(self) -> Tensor:
        position_embedding = []

        for i in range(len(self.kernel_sizes)):
            tf, sf = self.s2d_factors[i]
            stride = torch.as_tensor(self.strides[i])
            offset = torch.as_tensor(self.offsets[i], dtype=torch.float)
            factors = torch.tensor([tf, sf, sf])

            # After S2D, each output token represents a larger receptive field:
            # stride doubles per fold, offset shifts to the group center.
            eff_stride = stride * factors
            eff_offset = offset + (factors.float() - 1) / 2.0 * stride.float()

            conv_shape = self._calc_conv_shape(self.kernel_sizes[i], self.strides[i], self.offsets[i])
            tube_shape = conv_shape // factors

            pos_embed = get_3d_sincos_pos_embed(
                embed_dim=self.hidden_dim,
                tube_shape=tube_shape,
                kernel_size=self.kernel_sizes[i],
                stride=eff_stride,
                offset=eff_offset,
            )
            position_embedding.append(pos_embed)

        position_embedding = torch.cat(position_embedding, dim=0).contiguous()
        return position_embedding


class TubeViTLightningModule(pl.LightningModule):
    def __init__(
        self,
        num_classes,
        video_shape,
        num_layers,
        num_heads,
        hidden_dim,
        mlp_dim,
        lr: float = 3e-4,
        weight_decay: float = 0,
        weight_path: str = None,
        warmup_steps: int = 0,
        max_epochs: int = None,  # kept for checkpoint backward-compat; no longer drives the scheduler
        label_smoothing: float = 0.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        interpolated_kernels: bool = False,
        s2d_factors=None,
        image_num_classes: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.model = TubeViT(
            num_classes=num_classes,
            video_shape=video_shape,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            mlp_dim=mlp_dim,
            dropout=dropout,
            attention_dropout=attention_dropout,
            interpolated_kernels=interpolated_kernels,
            s2d_factors=s2d_factors,
        )

        self.lr = lr
        self.loss_func = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.example_input_array = Tensor(1, *video_shape)

        if weight_path is not None:
            self.model.load_state_dict(torch.load(weight_path), strict=False)
        self.warmup_steps = warmup_steps
        self.max_epochs = max_epochs
        self.weight_decay = weight_decay
        self.image_num_classes = image_num_classes
        if image_num_classes is not None:
            self.image_head = nn.Linear(hidden_dim, image_num_classes)
        else:
            self.image_head = None

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        if self.image_head is None:
            x, y = batch
            y_hat = self.model.heads(self.model.encode(x))
            loss = self.loss_func(y_hat, y)
            y_pred = torch.softmax(y_hat, dim=-1)
            self.log("train_loss", loss, prog_bar=True)
            self.log("train_acc", accuracy(y_pred, y, task="multiclass", num_classes=self.num_classes), prog_bar=True)
            self.log("train_f1", f1_score(y_pred, y, task="multiclass", num_classes=self.num_classes), prog_bar=True)
            return loss

        x, y, domain = batch
        total_loss = 0

        video_mask = domain == 0
        if video_mask.any():
            y_hat = self.model.heads(self.model.encode(x[video_mask]))
            loss = self.loss_func(y_hat, y[video_mask])
            y_pred = torch.softmax(y_hat, dim=-1)
            self.log("train_loss", loss, prog_bar=True)
            self.log(
                "train_acc",
                accuracy(y_pred, y[video_mask], task="multiclass", num_classes=self.num_classes),
                prog_bar=True,
            )
            self.log(
                "train_f1",
                f1_score(y_pred, y[video_mask], task="multiclass", num_classes=self.num_classes),
                prog_bar=True,
            )
            total_loss = total_loss + loss

        image_mask = domain == 1
        if image_mask.any():
            y_hat = self.image_head(self.model.encode(x[image_mask]))
            loss = self.loss_func(y_hat, y[image_mask])
            y_pred = torch.softmax(y_hat, dim=-1)
            self.log("train_img_loss", loss, prog_bar=True)
            self.log(
                "train_img_acc",
                accuracy(y_pred, y[image_mask], task="multiclass", num_classes=self.image_num_classes),
                prog_bar=True,
            )
            self.log(
                "train_img_f1",
                f1_score(y_pred, y[image_mask], task="multiclass", num_classes=self.image_num_classes),
                prog_bar=True,
            )
            total_loss = total_loss + loss

        return total_loss

    def validation_step(self, batch, batch_idx):
        if self.image_head is None:
            x, y = batch
            y_hat = self.model.heads(self.model.encode(x))
            loss = self.loss_func(y_hat, y)
            y_pred = torch.softmax(y_hat, dim=-1)
            self.log("val_loss", loss, prog_bar=True)
            self.log("val_acc", accuracy(y_pred, y, task="multiclass", num_classes=self.num_classes), prog_bar=True)
            self.log("val_f1", f1_score(y_pred, y, task="multiclass", num_classes=self.num_classes), prog_bar=True)
            return loss

        x, y, domain = batch
        total_loss = 0

        video_mask = domain == 0
        if video_mask.any():
            y_hat = self.model.heads(self.model.encode(x[video_mask]))
            loss = self.loss_func(y_hat, y[video_mask])
            y_pred = torch.softmax(y_hat, dim=-1)
            self.log("val_loss", loss, prog_bar=True)
            self.log(
                "val_acc",
                accuracy(y_pred, y[video_mask], task="multiclass", num_classes=self.num_classes),
                prog_bar=True,
            )
            self.log(
                "val_f1",
                f1_score(y_pred, y[video_mask], task="multiclass", num_classes=self.num_classes),
                prog_bar=True,
            )
            total_loss = total_loss + loss

        image_mask = domain == 1
        if image_mask.any():
            y_hat = self.image_head(self.model.encode(x[image_mask]))
            loss = self.loss_func(y_hat, y[image_mask])
            y_pred = torch.softmax(y_hat, dim=-1)
            self.log("val_img_loss", loss, prog_bar=True)
            self.log(
                "val_img_acc",
                accuracy(y_pred, y[image_mask], task="multiclass", num_classes=self.image_num_classes),
                prog_bar=True,
            )
            self.log(
                "val_img_f1",
                f1_score(y_pred, y[image_mask], task="multiclass", num_classes=self.image_num_classes),
                prog_bar=True,
            )
            total_loss = total_loss + loss

        return total_loss

    def on_train_epoch_end(self) -> None:
        self.log("lr", self.optimizers().optimizer.param_groups[0]["lr"], on_step=False, on_epoch=True)

    def configure_optimizers(self):
        # self.parameters(), not self.model.parameters(): image_head lives on this module
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        total_steps = self.trainer.estimated_stepping_batches
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: _cosine_with_warmup_lr_lambda(step, self.warmup_steps, total_steps),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> Any:
        x, y = batch
        y_hat = self(x)
        y_pred = torch.softmax(y_hat, dim=-1)

        return {"y": y, "y_pred": torch.argmax(y_pred, dim=-1), "y_prob": y_pred}
