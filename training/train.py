"""Train SignNet on data/asl_signs.npz with the GPU, then export ONNX for the browser.

python train.py [--epochs 60] [--batch 256]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from features import FEATURES
from model import SignNet

HERE = Path(__file__).parent


def augment(x):
    """Random timing, rotation, scale, aspect and shift per clip; points that were missing (all zero) stay zero."""
    b, t = x.shape[:2]
    # timing: stretch a random 70-100% window back to t frames (signing speed, early or late hand drop)
    length = 0.7 + 0.3 * torch.rand(b, 1, device=x.device)
    start = (1 - length) * torch.rand(b, 1, device=x.device)
    idx = ((start + length * torch.linspace(0, 1, t, device=x.device)) * (t - 1)).round().long()
    x = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[2]))

    pts = x.view(b, t, -1, 2)
    present = (pts != 0).any(-1, keepdim=True)
    angle = (torch.rand(b, device=x.device) - 0.5) * math.radians(30)
    cos, sin = torch.cos(angle), torch.sin(angle)
    rot = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)  # (B, 2, 2)
    scale = 0.8 + 0.4 * torch.rand(b, 1, 1, 1, device=x.device)
    aspect = torch.exp((torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.6)  # x/y stretch 0.74-1.35: camera shape
    stretch = torch.cat([aspect, 1 / aspect], -1)
    shift = (torch.rand(b, 1, 1, 2, device=x.device) - 0.5) * 0.2
    pts = torch.einsum('btpi,bji->btpj', pts, rot) * scale * stretch + shift
    return (pts * present).reshape(b, t, -1)


def evaluate(model, X, y, batch):
    model.eval()
    right = 0
    with torch.no_grad(), torch.autocast(X.device.type, dtype=torch.bfloat16):
        for i in range(0, len(X), batch):
            right += (model(X[i:i + batch]).argmax(-1) == y[i:i + batch]).sum().item()
    return right / len(X)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=HERE / 'data' / 'asl_signs.npz', type=Path)
    p.add_argument('--out', default=HERE / 'runs', type=Path)
    p.add_argument('--export', default=HERE.parent / 'models', type=Path)
    p.add_argument('--epochs', default=60, type=int)
    p.add_argument('--batch', default=256, type=int)
    p.add_argument('--lr', default=2e-3, type=float)
    p.add_argument('--val-people', default=3, type=int, help='participants held out for validation')
    args = p.parse_args(argv)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device:', torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU (no CUDA found)')
    torch.manual_seed(0)

    d = np.load(args.data)
    signs = d['signs'].tolist()
    held_out = np.unique(d['participant'])[-args.val_people:]  # unseen signers, not unseen clips
    val = np.isin(d['participant'], held_out)
    to = lambda a: torch.from_numpy(a).to(device)
    Xtr, ytr = to(d['X'][~val]).float(), to(d['y'][~val]).long()
    Xva, yva = to(d['X'][val]).float(), to(d['y'][val]).long()
    print(f'{len(Xtr)} train clips, {len(Xva)} validation clips from participants {held_out.tolist()}')

    model = SignNet(FEATURES, len(signs)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * math.ceil(len(Xtr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(Xtr), device=device)
        total = 0.0
        for i in range(0, len(Xtr), args.batch):
            idx = order[i:i + args.batch]
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = loss_fn(model(augment(Xtr[idx])), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        acc = evaluate(model, Xva, yva, args.batch * 4)
        print(f'epoch {epoch:3d}  loss {total / len(Xtr):.3f}  val acc {acc:.1%}')
        if acc > best:
            best = acc
            torch.save(model.state_dict(), args.out / 'best.pt')

    model.load_state_dict(torch.load(args.out / 'best.pt'))
    model.cpu().eval()
    args.export.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, d['X'].shape[1], FEATURES), args.export / 'word-signs.onnx',
                      input_names=['landmarks'], output_names=['logits'], external_data=False)
    (args.export / 'word-signs.json').write_text(json.dumps(
        {'signs': signs, 'frames': int(d['X'].shape[1]), 'val_accuracy': round(best, 4),
         'val_participants': held_out.tolist()}, indent=1))
    print(f'Best val acc {best:.1%}. Exported to {args.export}')
    return best


if __name__ == '__main__':
    main()
