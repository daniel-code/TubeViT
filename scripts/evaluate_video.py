"""Video-level UCF101 evaluation: average softmax over all non-overlapping 32-frame clips of each test video.

Checkpoints sharing a NAME are treated as seeds of one arm. Differences come with a 95% bootstrap CI over
UCF101 video groups (videos of one group share actor and background). --frame-order perturbs the clip to test
whether the model uses temporal information.

    python scripts/evaluate_video.py -r <UCF-101> -a <annotations> -m A=a42.ckpt -m A=a43.ckpt -m B=b42.ckpt \
        --frame-order normal --frame-order shuffle
"""

import os
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import click
import torch
from center_clip import CLASSES, FRAMES, SIZE, build, read_split
from torchcodec.decoders import VideoDecoder
from torchvision.transforms.v2 import functional as TF

ORDERS = ("normal", "shuffle", "reverse", "static")


def load_window(path, start, num_frames):
    try:
        indices = [min(start + k, num_frames - 1) for k in range(FRAMES)]
        return TF.resize(VideoDecoder(path).get_frames_at(indices).data, [SIZE, SIZE], antialias=True)
    except RuntimeError:  # some UCF101 files have undecodable trailing frames
        return None


def reorder(x, order, generator):
    """x: (N, C, T, H, W)."""
    if order == "shuffle":
        return torch.stack([clip[:, torch.randperm(FRAMES, generator=generator).to(x.device)] for clip in x])
    if order == "reverse":
        return x.flip(2)
    if order == "static":
        return x[:, :, FRAMES // 2 : FRAMES // 2 + 1].expand_as(x)
    return x


def bootstrap(diff, groups, label):
    """diff: per-video accuracy difference."""
    n = int(groups.max()) + 1
    total = torch.zeros(n).index_add_(0, groups, diff)
    count = torch.bincount(groups, minlength=n).float()
    draws = torch.randint(n, (5000, n), generator=torch.Generator().manual_seed(0))
    samples = 100 * total[draws].sum(1) / count[draws].sum(1)
    low, high = samples.quantile(0.025), samples.quantile(0.975)
    print(f"{label}: {100 * diff.mean():+.2f}  95% CI [{low:+.2f}, {high:+.2f}]")


@click.command()
@click.option("-r", "--dataset-root", type=click.Path(exists=True), required=True)
@click.option("-a", "--annotation-path", type=click.Path(exists=True), required=True)
@click.option("-m", "--model", "models", multiple=True, required=True, help="NAME=checkpoint, repeatable.")
@click.option("--frame-order", "orders", type=click.Choice(ORDERS), multiple=True, default=("normal",))
@click.option("--every", type=int, default=1, show_default=True, help="Use every Nth video (quick check).")
def main(dataset_root, annotation_path, models, orders, every):
    torch.set_num_threads(1)
    items = read_split(annotation_path, "testlist01.txt")[::every]
    nets = []
    for spec in models:
        name, path = spec.split("=", 1)
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        nets.append((name, build({k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")})))

    windows = []
    for i, (path, _) in enumerate(items):
        n = len(VideoDecoder(os.path.join(dataset_root, path)))
        windows += [(i, s, n) for s in (range(0, n - FRAMES + 1, FRAMES) if n >= FRAMES else [0])]

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    generator = torch.Generator().manual_seed(0)
    labels = torch.tensor([y for _, y in items])
    scores = {(m, o): torch.zeros(len(items), CLASSES) for m in range(len(nets)) for o in orders}
    hits = {key: 0 for key in scores}
    clips = torch.zeros(len(items))
    pending, starts = deque(), iter(range(0, len(windows), 32))
    with ThreadPoolExecutor(12) as pool:

        def submit():
            b = next(starts, None)
            if b is not None:
                chunk = windows[b : b + 32]
                paths = [os.path.join(dataset_root, items[i][0]) for i, _, _ in chunk]
                pending.append([(w[0], pool.submit(load_window, p, w[1], w[2])) for p, w in zip(paths, chunk)])

        for _ in range(3):
            submit()
        while pending:
            loaded = [(i, f.result()) for i, f in pending.popleft()]
            submit()
            loaded = [(i, c) for i, c in loaded if c is not None]
            if not loaded:
                continue
            video = torch.tensor([i for i, _ in loaded])
            clips.index_add_(0, video, torch.ones(len(video)))
            x = torch.stack([c for _, c in loaded]).cuda().float().div_(255).sub_(mean).div_(std).transpose(1, 2)
            for order in orders:
                inputs = reorder(x, order, generator)
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    for m, (_, net) in enumerate(nets):
                        prob = net(inputs).float().softmax(1).cpu()
                        scores[m, order].index_add_(0, video, prob)
                        hits[m, order] += (prob.argmax(1) == labels[video]).sum().item()

    ok = clips > 0
    print(f"{int(clips.sum())} of {len(windows)} clips, {int(ok.sum())} videos")
    correct = {key: (s.argmax(1) == labels)[ok].float() for key, s in scores.items()}
    for (m, order), c in correct.items():
        clip_acc = 100 * hits[m, order] / clips.sum()
        print(f"{nets[m][0]} {order:8s} video {100 * c.mean():.2f}  clip {clip_acc:.2f}  {models[m]}")

    names = [re.search(r"(v_\w+_g\d+)_", path).group(1) for path, _ in items]
    index = {name: i for i, name in enumerate(sorted(set(names)))}
    groups = torch.tensor([index[name] for name in names])[ok]
    arms = list(dict.fromkeys(name for name, _ in nets))

    def arm_mean(arm, order):
        return torch.stack([correct[m, order] for m, (name, _) in enumerate(nets) if name == arm]).mean(0)

    for arm in arms[1:]:
        bootstrap(arm_mean(arm, orders[0]) - arm_mean(arms[0], orders[0]), groups, f"{arm} - {arms[0]} ({orders[0]})")
    for arm in arms:
        for order in orders[1:]:
            bootstrap(arm_mean(arm, order) - arm_mean(arm, orders[0]), groups, f"{arm}: {order} - {orders[0]}")


if __name__ == "__main__":
    main()
