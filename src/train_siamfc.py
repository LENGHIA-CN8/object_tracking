from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.data.siamfc_pairs import SiamFCPairDataset
from src.models.siamfc import SiamFCNet, make_response_label


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(args: argparse.Namespace) -> dict:
    device = choose_device(args.device)
    dataset = SiamFCPairDataset(
        args.data,
        pairs_per_epoch=args.pairs_per_epoch,
        max_frame_gap=args.max_frame_gap,
        negative_shift=args.negative_shift,
        seed=args.seed,
    )
    val_len = max(1, int(len(dataset) * args.val_fraction))
    train_len = len(dataset) - val_len
    train_set, val_set = random_split(dataset, [train_len, val_len], generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = SiamFCNet(out_channels=args.channels).to(device)
    if args.resume and args.resume.exists():
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    label_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
    best_val = float("inf")
    history = []
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss = run_epoch(model, train_loader, criterion, optimizer, label_cache, device)
        val_loss = run_epoch(model, val_loader, criterion, None, label_cache, device)
        elapsed = time.perf_counter() - start
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "seconds": elapsed}
        history.append(row)
        print(json.dumps(row))

        checkpoint = {
            "model": model.state_dict(),
            "epoch": epoch,
            "out_channels": args.channels,
            "history": history,
            "args": vars(args),
        }
        torch.save(checkpoint, args.out)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(checkpoint, args.best_out)

    if args.export:
        export_torchscript(args.best_out if args.best_out.exists() else args.out, args.export, device)
    return {"history": history, "best_val": best_val}


def run_epoch(
    model: SiamFCNet,
    loader: DataLoader,
    criterion,
    optimizer,
    label_cache: dict[tuple[int, torch.device], torch.Tensor],
    device: torch.device,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    losses = []
    iterator = tqdm(loader, leave=False, desc="train" if is_train else "val")
    for exemplar, search in iterator:
        exemplar = exemplar.to(device)
        search = search.to(device)
        response = model(exemplar, search)
        size = response.shape[-1]
        key = (size, device)
        if key not in label_cache:
            label_cache[key] = make_response_label(size=size, radius=2, device=device)
        label = label_cache[key].expand(response.shape[0], 1, size, size)
        loss = criterion(response, label)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
        iterator.set_postfix(loss=f"{losses[-1]:.4f}")
    return sum(losses) / max(1, len(losses))


def export_torchscript(checkpoint_path: Path, out_path: Path, device: torch.device | str = "cpu") -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = SiamFCNet(out_channels=int(checkpoint.get("out_channels", 64)))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    exemplar = torch.randn(1, 3, 127, 127)
    search = torch.randn(1, 3, 255, 255)
    traced = torch.jit.trace(model, (exemplar, search))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a SiamFC model on prepared OTB/ImageNet-style sequences.")
    parser.add_argument("--data", default=Path("data/otb_subset"), type=Path)
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--pairs-per-epoch", default=1000, type=int)
    parser.add_argument("--max-frame-gap", default=25, type=int)
    parser.add_argument("--negative-shift", default=0.15, type=float)
    parser.add_argument("--channels", default=64, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument("--pos-weight", default=8.0, type=float)
    parser.add_argument("--val-fraction", default=0.1, type=float)
    parser.add_argument("--workers", default=0, type=int)
    parser.add_argument("--seed", default=13, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", default=None, type=Path)
    parser.add_argument("--out", default=Path("weights/siamfc_last.pth"), type=Path)
    parser.add_argument("--best-out", default=Path("weights/siamfc_best.pth"), type=Path)
    parser.add_argument("--export", default=Path("weights/siamfc.torchscript.pt"), type=Path)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
