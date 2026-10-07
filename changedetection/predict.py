"""Predict a binary change mask for one image pair without a ground-truth label."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from .datasets.change_detection import _read_image
from .engine import build_model, load_model_weights, make_transform, validate_args


def main(argv=None):
    p = argparse.ArgumentParser(description='S2TANet image-pair inference')
    p.add_argument('--image-a', required=True)
    p.add_argument('--image-b', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--output', required=True, help='Output PNG mask (0 or 255)')
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--height', type=int, default=256)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backend', choices=['auto', 'torch', 'cuda'], default='auto')
    p.set_defaults(batch_size=1, num_workers=0, pretrained=None)
    args = p.parse_args(argv)
    validate_args(p, args)
    if Path(args.output).suffix.lower() != '.png':
        p.error('--output must end in .png')
    a, b = _read_image(args.image_a), _read_image(args.image_b)
    if a.shape != b.shape:
        p.error('The two images must have the same shape.')
    image, _ = make_transform(args, training=False)(np.concatenate((a, b), axis=2), np.zeros(a.shape[:2], np.uint8))
    image = image[None].to(args.device, dtype=torch.float32)
    model = build_model(args)
    load_model_weights(model, args.weights)
    model.eval()
    with torch.no_grad():
        mask = (model(image[:, :3], image[:, 3:6]) > 0.5)[0, 0].cpu().numpy().astype(np.uint8) * 255
    # Labels and probabilities are predicted on the configured training grid.
    # Nearest-neighbor resizing restores the input image dimensions.
    mask = cv2.resize(mask, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode('.png', mask)
    if not ok:
        raise OSError(f'Cannot encode prediction: {path}')
    encoded.tofile(str(path))
    print(f'Saved change mask: {path}')


if __name__ == '__main__':
    main()
