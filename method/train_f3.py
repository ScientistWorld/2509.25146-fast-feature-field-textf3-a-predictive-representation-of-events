"""Train F3 on the gym's event dataset and write prediction artifacts.

Training follows the paper's supplement S.3 and the official training options
(``confs/ff/trainoptions/patchff_fullcardaym3ed_small_20ms.yml``): AdamW, learning
rate decaying linearly from 5e-5 to 5e-6 over training, weight decay 0.01,
batch size 8, 200 epochs, focal loss (gamma = 2) and random sub-sampling of the
input events with the target events unchanged (the official loader draws a
random number of context events per sample; here each sample keeps a random
fraction of its past events, uniform in [keep_min, keep_max]). The checkpoint
with the lowest validation loss is kept.

Outputs (the artifact contract in data/event_data.py):
  <output-dir>/dev/<experiment>.npz, <output-dir>/test/<experiment>.npz, <output-dir>/weights.pt
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from data import event_data
from method.f3_model import F3Config, FastFeatureField, count_parameters, focal_loss_with_logits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-end-factor", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--keep-min", type=float, default=0.5)
    p.add_argument("--keep-max", type=float, default=1.0)
    p.add_argument("--train-size", type=int, default=0, help="0 = all training samples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="outputs/f3")
    p.add_argument("--checkpoint", default="checkpoints/f3.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-predict", action="store_true")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(device: torch.device) -> FastFeatureField:
    return FastFeatureField(F3Config()).to(device)


@torch.no_grad()
def eval_loss(model, past: torch.Tensor, future: torch.Tensor, batch: int = 100) -> float:
    model.eval()
    total, count = 0.0, 0
    for i in range(0, past.shape[0], batch):
        p = past[i : i + batch].float()
        f = future[i : i + batch].float()
        total += float(focal_loss_with_logits(model(p), f)) * p.shape[0]
        count += p.shape[0]
    return total / max(count, 1)


@torch.no_grad()
def predict(model, past_np: np.ndarray, device: torch.device, batch: int = 100) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, past_np.shape[0], batch):
        p = torch.from_numpy(past_np[i : i + batch]).to(device).float()
        out.append(torch.sigmoid(model(p)).float().cpu().numpy())
    return np.concatenate(out)


def write_artifacts(model, output_dir: Path, device: torch.device) -> None:
    for slice_name in event_data.SLICES:
        for exp in event_data.EXPERIMENTS:
            probs = predict(model, event_data.load_inputs(slice_name, exp), device)
            event_data.save_predictions(output_dir, slice_name, exp, probs)
    torch.save(model.state_dict(), output_dir / "weights.pt")


def train(args: argparse.Namespace, model: FastFeatureField | None = None) -> FastFeatureField:
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if model is None:
        model = build_model(device)
    model = model.to(device)
    n_params = count_parameters(model)
    print(json.dumps({"param_count": n_params, "device": str(device)}), flush=True)

    train_np = event_data.load_train()
    val_np = event_data.load_val()
    n_train = train_np["past"].shape[0] if args.train_size <= 0 else min(args.train_size, train_np["past"].shape[0])
    tr_past = torch.from_numpy(train_np["past"][:n_train]).to(device)
    tr_future = torch.from_numpy(train_np["future"][:n_train]).to(device)
    va_past = torch.from_numpy(val_np["past"]).to(device)
    va_future = torch.from_numpy(val_np["future"]).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=args.lr_end_factor, total_iters=max(1, args.epochs)
    )
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    best_val, best_state, best_epoch = float("inf"), None, -1
    ckpt = Path(args.checkpoint)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        start = time.time()
        order = torch.randperm(n_train, generator=gen).to(device)
        losses = []
        for i in range(0, n_train, args.batch_size):
            idx = order[i : i + args.batch_size]
            past = tr_past[idx].float()
            future = tr_future[idx].float()
            keep = torch.empty(past.shape[0], 1, 1, 1, device=device).uniform_(args.keep_min, args.keep_max)
            past = past * (torch.rand_like(past) < keep).float()
            loss = focal_loss_with_logits(model(past), future)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        train_loss = float(torch.stack(losses).mean())
        val = eval_loss(model, va_past, va_future)
        if val < best_val:
            best_val, best_epoch = val, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save({"model": best_state, "config": vars(F3Config()), "epoch": best_epoch, "val_loss": best_val}, ckpt)
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val, 6),
                    "lr": optimizer.param_groups[0]["lr"],
                    "sec": round(time.time() - start, 2),
                }
            ),
            flush=True,
        )
    model.load_state_dict(best_state)
    print(json.dumps({"best_epoch": best_epoch, "best_val_loss": best_val}), flush=True)
    return model


def main() -> None:
    args = parse_args()
    model = train(args)
    if args.no_predict:
        return
    device = next(model.parameters()).device
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_artifacts(model, out, device)
    meta = {"method": out.name, "param_count": count_parameters(model), "args": vars(args)}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
