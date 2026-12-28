"""UCF101 centre-clip tools: one 32-frame clip per video, no augmentation.

fit-head: train attention pooling + linear head on a frozen TubeViT and bake it into a weight file.
evaluate: centre-clip accuracy of weight files or Lightning checkpoints.
"""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import click
import torch
from torch.nn import functional as F
from torchcodec.decoders import VideoDecoder
from torchvision.transforms.v2 import functional as TF

from tubevit.model import TubeViT

FRAMES, SIZE, TOKENS, DIM, CLASSES = 32, 224, 539, 768, 101


def read_split(annotation_path, name):
    with open(os.path.join(annotation_path, "classInd.txt")) as f:
        classes = {c: int(i) - 1 for i, c in (line.split() for line in f if line.strip())}
    with open(os.path.join(annotation_path, name)) as f:
        paths = [line.split()[0] for line in f if line.strip()]
    return [(p, classes[p.split("/")[0]]) for p in paths]


def load_clip(path):
    """Centre clip as uint8 TCHW, falling back to the first frames; None if undecodable."""
    decoder = VideoDecoder(path)
    n = len(decoder)
    for start in (max(0, (n - FRAMES) // 2), 0):
        try:
            clip = decoder.get_frames_at([min(start + k, n - 1) for k in range(FRAMES)]).data
            return TF.resize(clip, [SIZE, SIZE], antialias=True)
        except RuntimeError:
            continue
    return None


def batches(root, items, batch_size=32, ahead=3):
    """Yield (normalised CTHW batch on GPU, labels), skipping undecodable videos."""
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    pending = deque()
    starts = iter(range(0, len(items), batch_size))
    with ThreadPoolExecutor(12) as pool:

        def submit():
            i = next(starts, None)
            if i is not None:
                chunk = items[i : i + batch_size]
                pending.append([(pool.submit(load_clip, os.path.join(root, p)), y) for p, y in chunk])

        for _ in range(ahead):
            submit()
        while pending:
            loaded = [(f.result(), y) for f, y in pending.popleft()]
            submit()
            loaded = [(c, y) for c, y in loaded if c is not None]
            if loaded:
                x = torch.stack([c for c, _ in loaded]).cuda().float().div_(255).sub_(mean).div_(std)
                yield x.transpose(1, 2), torch.tensor([y for _, y in loaded], device="cuda")


def build(state):
    model = TubeViT(
        CLASSES,
        [3, FRAMES, SIZE, SIZE],
        num_layers=12,
        num_heads=12,
        hidden_dim=DIM,
        mlp_dim=3072,
        interpolated_kernels="sparse_tubes_tokenizer.conv_proj_weight" in state,
    )
    model.load_state_dict(state)
    return model.eval().cuda()


def score(model, root, items):
    correct = total = 0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for x, y in batches(root, items):
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return 100 * correct / total, total


@click.group()
def cli():
    torch.set_num_threads(1)


@cli.command()
@click.option("-r", "--dataset-root", type=click.Path(exists=True), required=True)
@click.option("-a", "--annotation-path", type=click.Path(exists=True), required=True)
@click.option("-i", "--input-path", type=click.Path(exists=True), required=True, help="TubeViT weight file.")
@click.option("-o", "--output-path", type=click.Path(), required=True, help="Same weights with the trained head.")
@click.option("--lr", type=float, default=1e-2, show_default=True)
@click.option("--epochs", type=int, default=30, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def fit_head(dataset_root, annotation_path, input_path, output_path, lr, epochs, seed):
    items = read_split(annotation_path, "trainlist01.txt")
    state = torch.load(input_path)
    model = build(state)

    x_all = torch.empty(len(items), TOKENS, DIM, dtype=torch.float16, device="cuda")
    labels, n = [], 0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for x, y in batches(dataset_root, items):
            x_all[n : n + len(y)] = model.encoder(model.sparse_tubes_tokenizer(x) + model.pos_embedding)
            labels.append(y)
            n += len(y)
    y_all = torch.cat(labels)
    del model, x

    torch.manual_seed(seed)
    sample = x_all[:n:16].float()
    mean, std = sample.mean((0, 1)), sample.std((0, 1)) + 1e-6
    del sample
    att = torch.zeros(DIM, device="cuda", requires_grad=True)
    weight = torch.zeros(DIM, CLASSES, device="cuda", requires_grad=True)
    bias = torch.zeros(CLASSES, device="cuda", requires_grad=True)
    optimizer = torch.optim.AdamW([att, weight, bias], lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * -(-n // 256))
    for _ in range(epochs):
        for idx in torch.randperm(n, device="cuda").split(256):
            x = (x_all[idx].float() - mean) / std
            pooled = (x * (x @ att).softmax(1)[..., None]).sum(1)
            loss = F.cross_entropy(pooled @ weight + bias, y_all[idx], label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
    print(f"trained on {n} videos, final loss {loss.item():.3f}")

    # Fold the standardisation into the head. Softmax ignores the constant shift in the attention logits.
    with torch.no_grad():
        state["attention_pooling.W.weight"] = (att / std)[None].cpu()
        state["attention_pooling.W.bias"] = torch.zeros(1)
        state["heads.head.weight"] = (weight / std[:, None]).T.contiguous().cpu()
        state["heads.head.bias"] = (bias - (mean / std) @ weight).cpu()
    torch.save(state, output_path)


@cli.command()
@click.option("-r", "--dataset-root", type=click.Path(exists=True), required=True)
@click.option("-a", "--annotation-path", type=click.Path(exists=True), required=True)
@click.argument("paths", nargs=-1, type=click.Path(exists=True), required=True)
def evaluate(dataset_root, annotation_path, paths):
    items = read_split(annotation_path, "testlist01.txt")
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=False)
        if "state_dict" in state:
            state = {k.removeprefix("model."): v for k, v in state["state_dict"].items() if k.startswith("model.")}
        acc, total = score(build(state), dataset_root, items)
        print(f"centre-clip acc {acc:.2f} ({total} videos) {path}", flush=True)


if __name__ == "__main__":
    cli()
