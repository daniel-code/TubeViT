import click
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torchvision.models import ViT_B_16_Weights

from tubevit.model import TubeViT


@click.command()
@click.option("-nc", "--num-classes", type=int, default=101, help="num of classes of dataset.")
@click.option("-f", "--frames-per-clip", type=int, default=32, help="frame per clip.")
@click.option("-v", "--video-size", type=click.Tuple([int, int]), default=(224, 224), help="frame per clip.")
@click.option(
    "-o",
    "--output-path",
    type=click.Path(),
    default="tubevit_b_(a+iv)+(d+v)+(e+iv)+(f+v).pt",
    help="output model weight name.",
)
@click.option(
    "--interpolated-kernels",
    is_flag=True,
    default=False,
    show_default=True,
    help="Produce weights for the interpolated-kernel variant (single shared kernel). "
    "Default produces independent per-tube weights (paper main results).",
)
@click.option(
    "--pos-embed",
    type=click.Choice(["sincos", "learned"]),
    default="sincos",
    show_default=True,
    help="sincos: fixed 3D sincos (paper). learned: pretrained ViT spatial pos embedding sampled at each "
    "tube token's physical centre (ablation; carries no temporal position).",
)
def main(num_classes, frames_per_clip, video_size, output_path, interpolated_kernels, pos_embed):
    x = np.random.random((1, 3, frames_per_clip, video_size[0], video_size[1]))
    x = Tensor(x)
    print("x: ", x.shape)

    y = np.random.randint(0, 1, size=(1, num_classes))
    y = Tensor(y)
    print("y: ", y.shape)

    model = TubeViT(
        num_classes=num_classes,
        video_shape=x.shape[1:],
        num_layers=12,
        num_heads=12,
        hidden_dim=768,
        mlp_dim=3072,
        interpolated_kernels=interpolated_kernels,
    )

    weights = ViT_B_16_Weights.DEFAULT.get_state_dict(progress=True)
    patch_weight = weights.pop("conv_proj.weight")  # (768, 3, 16, 16)
    patch_bias = weights.pop("conv_proj.bias")
    vit_pos = weights.pop("encoder.pos_embedding")  # (1, 197, 768), learned
    weights.pop("heads.head.weight")
    weights.pop("heads.head.bias")

    model.load_state_dict(weights, strict=False)

    tokenizer = model.sparse_tubes_tokenizer
    kernel_sizes = [tokenizer.kernel_sizes[0]] if interpolated_kernels else tokenizer.kernel_sizes
    kernels = [inflate_patch_kernel(patch_weight, k) for k in kernel_sizes]
    if interpolated_kernels:
        tokenizer.conv_proj_weight = torch.nn.Parameter(kernels[0])
    else:
        for i, w in enumerate(kernels):
            tokenizer.conv_proj_weights[i] = torch.nn.Parameter(w)
    for b in tokenizer.conv_proj_biases:
        b.data.copy_(patch_bias)

    # The fixed 3D sincos table has per-token norm ~sqrt(hidden_dim / 2) (~19.6), about 14x the
    # pretrained learned pos embedding (~1.4). At that scale it drowns the patch tokens and the
    # pretrained encoder sees mostly position (ImageNet zero-shot drops to near chance), so match
    # it to the pretrained scale. pos_embedding is a buffer, so the scale travels with the weight file.
    pos = model.pos_embedding
    if pos_embed == "learned":
        pos.copy_(sample_learned_pos(vit_pos[0, 1:], model))
    else:
        pos.mul_(vit_pos[0, 1:].norm(dim=-1).mean() / pos.norm(dim=-1).mean())

    torch.save(model.state_dict(), output_path)


def sample_learned_pos(vit_pos: Tensor, model: TubeViT) -> Tensor:
    """Bilinearly sample the ViT patch pos embedding (N, D) at every tube token's spatial centre."""
    grid_size = int(len(vit_pos) ** 0.5)
    _, _, height, width = model.video_shape.tolist()
    centres = []
    for kernel, stride, offset in zip(model.kernel_sizes, model.strides, model.offsets):
        t, h, w = model._calc_conv_shape(kernel, stride, offset).tolist()
        y = (torch.arange(h) * stride[1] + offset[1] + kernel[1] / 2) / height * 2 - 1
        x = (torch.arange(w) * stride[2] + offset[2] + kernel[2] / 2) / width * 2 - 1
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        centres.append(torch.stack([xx, yy], dim=-1).reshape(-1, 2).repeat(t, 1))
    grid = torch.cat(centres)[None, None]
    table = vit_pos.T.reshape(1, -1, grid_size, grid_size)
    return F.grid_sample(table, grid, padding_mode="border", align_corners=False)[0, :, 0].T


def inflate_patch_kernel(weight: Tensor, kernel_size) -> Tensor:
    """Inflate a 2D ViT patch kernel (D, C, H, W) to a 3D tube kernel (D, C, kt, kh, kw).

    Scaled so the tube responds to spatio-temporally constant input like the original patch did:
    the spatial resize is multiplied by the area ratio and the temporal repeat is divided by kt.
    """
    kt, kh, kw = kernel_size
    h, w = weight.shape[-2:]
    weight = F.interpolate(weight, (kh, kw), mode="bilinear", antialias=True) * (h * w) / (kh * kw)
    return weight.unsqueeze(2).repeat(1, 1, kt, 1, 1) / kt


if __name__ == "__main__":
    main()
