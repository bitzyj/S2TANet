"""Training and evaluation for the sole released S2TANet method."""
import argparse
import json
import math
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .datasets import transforms
from .datasets import ChangeDetectionDataset
from .utils.metrics import ConfuseMatrixMeter
from .models import S2TANet
from .utils.ops import set_backend, backend_status
from .utils.config import parse_config_args

MODEL_NAME = "S2TANet"

def BCEDiceLoss(inputs, targets):
    bce = F.binary_cross_entropy(inputs, targets)
    inter = (inputs * targets).sum()
    eps = 1e-5
    dice = (2 * inter + eps) / (inputs.sum() + targets.sum() + eps)
    return bce + 1 - dice

def make_transform(args, training):
    # Preserve the source normalization, augmentation order, and ToTensor's
    # reversal of all six channels (including the temporal branch ordering).
    operations = [transforms.Normalize([0.406, 0.456, 0.485] * 2, [0.225, 0.224, 0.229] * 2),
                  transforms.Scale(args.width, args.height)]
    if training:
        operations += [transforms.RandomCropResize(int(7. / 224. * args.width)),
                       transforms.RandomFlip(), transforms.RandomExchange()]
    return transforms.Compose(operations + [transforms.ToTensor()])

def make_loader(args, split, training=False):
    root = args.data_root or str(Path("data") / args.dataset)
    data = ChangeDetectionDataset(split, file_root=root, transform=make_transform(args, training))
    if not len(data):
        raise ValueError(f"Empty {split} split at {root}")
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=training,
                        num_workers=args.num_workers, drop_last=training)
    if not len(loader):
        raise ValueError("The training set is smaller than --batch-size; no full batch is available.")
    return loader

def build_model(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu or install a CUDA-enabled PyTorch.")
    set_backend(args.backend)
    model = S2TANet(
        checkpoint_path=None if getattr(args, "resume", None) else args.pretrained,
        init_device="cpu")
    return model.to(args.device)

def load_model_weights(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    if state and all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return checkpoint

@torch.no_grad()
def evaluate(model, loader, device, prediction_dir=None):
    model.eval()
    meter = ConfuseMatrixMeter(n_class=2)
    losses = []
    index = 0
    for images, targets in loader:
        images = images.to(device, dtype=torch.float32)
        targets = targets.to(device, dtype=torch.float32)
        output = model(images[:, :3], images[:, 3:6])
        losses.append(BCEDiceLoss(output, targets).item())
        predictions = (output > 0.5).long().cpu().numpy()
        meter.update_cm(predictions, targets.cpu().numpy())
        if prediction_dir:
            for mask in predictions:
                filename = Path(loader.dataset.file_list[index]).with_suffix(".png")
                path = Path(prediction_dir) / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                success, encoded = cv2.imencode(".png", mask[0].astype(np.uint8) * 255)
                if not success:
                    raise OSError(f"Cannot save prediction: {path}")
                encoded.tofile(str(path))
                index += 1
    return {"loss": sum(losses) / len(losses),
            **{key: float(value) for key, value in meter.get_scores().items()}}

def parser(default_dataset="SYSU", testing=False):
    p = argparse.ArgumentParser(description=MODEL_NAME)
    p.add_argument("--config", help="YAML defaults; command-line options take precedence")
    p.add_argument("--dataset", choices=["SYSU", "LEVIR", "SECOND"], default=default_dataset)
    p.add_argument("--data-root", "--file_root", dest="data_root", help="Dataset directory containing A, B, label, list")
    p.add_argument("--pretrained", help="Official sam2_hiera_large.pt; used before task training")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", choices=["auto", "torch", "cuda"], default="auto")
    p.add_argument("--width", "--inWidth", dest="width", type=int, default=256)
    p.add_argument("--height", "--inHeight", dest="height", type=int, default=256)
    p.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=16)
    p.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=0)
    if testing:
        p.add_argument("--weights", required=True, help="best_model.pth or checkpoint.pth.tar")
        p.add_argument("--split", choices=["val", "test"], default="test")
        p.add_argument("--predictions", help="Optional directory for binary prediction PNGs")
        p.add_argument("--metrics", help="Optional output JSON for evaluation metrics")
    else:
        p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=60000)
        p.add_argument("--lr", type=float, default=5e-4)
        p.add_argument("--lr-mode", "--lr_mode", dest="lr_mode", choices=["poly", "step"], default="poly")
        p.add_argument("--step-loss", "--step_loss", dest="step_loss", type=int, default=100)
        p.add_argument("--savedir", default="results/S2TANet")
        p.add_argument("--resume", help="Training checkpoint to resume, including optimizer and step")
        p.add_argument("--from-scratch", action="store_true", help="Explicitly allow a randomly initialized frozen backbone")
        p.add_argument("--test-after-training", action="store_true")
        p.add_argument("--seed", type=int, default=2333)
    return p

def validate_args(p, args):
    if args.batch_size < 1 or args.num_workers < 0:
        p.error("batch-size must be positive and num-workers must be nonnegative")
    if min(args.width, args.height) < 64 or args.width % 32 or args.height % 32:
        p.error("width and height must be multiples of 32 and at least 64 (paper: 256x256)")

def train_main(default_dataset="SYSU", argv=None):
    p = parser(default_dataset)
    args = parse_config_args(p, "train", argv)
    validate_args(p, args)
    if args.max_steps < 1 or args.lr <= 0 or args.step_loss < 1:
        p.error("max-steps, lr and step-loss must be positive")
    if not args.pretrained and not args.resume and not args.from_scratch:
        p.error("Provide --pretrained, --resume, or explicitly request --from-scratch.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    train_loader = make_loader(args, "train", training=True)
    val_loader = make_loader(args, "val")
    model = build_model(args)
    # Keep the original Adam configuration and parameter ordering.
    optimizer = torch.optim.Adam(model.parameters(), args.lr, (0.9, 0.99), eps=1e-8, weight_decay=1e-4)
    step, epoch, best = 0, 0, float("-inf")
    if args.resume:
        checkpoint = load_model_weights(model, args.resume)
        optimizer.load_state_dict(checkpoint["optimizer"])
        epoch = checkpoint["epoch"]
        step = checkpoint.get("step", epoch * len(train_loader))
        best = checkpoint.get("best_F1", checkpoint.get("F_val", float("-inf")))
    output_dir = Path(args.savedir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)
    if args.resume and not (output_dir / "best_model.pth").exists():
        previous_best = Path(args.resume).resolve().parent / "best_model.pth"
        if previous_best.is_file():
            shutil.copy2(previous_best, output_dir / "best_model.pth")
        else:
            # A checkpoint alone does not contain historical best-model weights.
            # Start the best-model selection for the resumed run from this point.
            best = float("-inf")
    print(json.dumps({"model": MODEL_NAME, "operators": backend_status(), "start_step": step}))
    total_epochs = math.ceil(args.max_steps / len(train_loader))
    schedule_steps = total_epochs * len(train_loader)
    while step < args.max_steps:
        model.train()
        losses = []
        for images, targets in train_loader:
            lr = args.lr * ((0.1 ** (epoch // args.step_loss)) if args.lr_mode == "step"
                            else (1 - step / schedule_steps) ** 0.9)
            if epoch == 0 and step < 200:
                lr = args.lr * 0.9 * (step + 1) / 200 + 0.1 * args.lr
            for group in optimizer.param_groups:
                group["lr"] = lr
            images = images.to(args.device, dtype=torch.float32)
            targets = targets.to(args.device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            output = model(images[:, :3], images[:, 3:6])
            loss = BCEDiceLoss(output, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step}")
            loss.backward()
            optimizer.step()
            step += 1
            losses.append(loss.item())
            if step == 1 or step % 5 == 0:
                print(f"step {step}/{args.max_steps} loss={loss.item():.6f} lr={lr:.8g}", flush=True)
            if step >= args.max_steps:
                break
        scores = evaluate(model, val_loader, args.device)
        epoch += 1
        if scores["F1"] >= best:
            best = scores["F1"]
            torch.save(model.state_dict(), output_dir / "best_model.pth")
        torch.save({"epoch": epoch, "step": step, "model_name": MODEL_NAME,
                    "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "best_F1": best, "F_val": scores["F1"], "args": vars(args)},
                   output_dir / "checkpoint.pth.tar")
        record = {"epoch": epoch, "step": step, "train_loss": sum(losses)/len(losses), "val": scores}
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    if args.test_after_training:
        load_model_weights(model, output_dir / "best_model.pth")
        print(json.dumps({"test": evaluate(model, make_loader(args, "test"), args.device)}))

def test_main(argv=None):
    p = parser(testing=True)
    args = parse_config_args(p, "test", argv)
    validate_args(p, args)
    loader = make_loader(args, args.split)
    model = build_model(args)
    load_model_weights(model, args.weights)
    report = {"operators": backend_status(), args.split: evaluate(model, loader, args.device, args.predictions)}
    if args.metrics:
        path = Path(args.metrics)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
