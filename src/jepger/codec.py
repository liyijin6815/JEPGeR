"""MAISI autoencoder and overlapping tiled latent encoding and decoding."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F


def load_vae(config, checkpoint, device):
    from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi

    definition = json.loads(Path(config).read_text(encoding="utf-8"))
    model = AutoencoderKlMaisi(**definition)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def _starts(length: int, window: int, stride: int) -> list[int]:
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    last = length - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def _weight(shape, device):
    axes = []
    for n in shape:
        # Positive at the boundary; avoids zero coverage on outer image edges.
        a = torch.hann_window(n + 2, periodic=False, device=device)[1:-1]
        axes.append(a.clamp_min(0.05))
    return axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]


@torch.inference_mode()
def encode_volume(model, image: torch.Tensor, window: int = 96, stride: int = 64):
    """Return posterior mean [B,4,D/4,H/4,W/4] for [B,1,D,H,W]."""
    if image.ndim != 5 or image.shape[1] != 1 or any(n % 4 for n in image.shape[-3:]):
        raise ValueError("MAISI input must be [B,1,D,H,W] with multiples of four")
    if window % 4 or stride % 4:
        raise ValueError("Tiling must align to the MAISI downsampling factor")
    shape = image.shape[-3:]
    out = torch.zeros((image.shape[0], 4, *(n // 4 for n in shape)), device=image.device)
    count = torch.zeros_like(out[:, :1])
    for d in _starts(shape[0], window, stride):
        for h in _starts(shape[1], window, stride):
            for w in _starts(shape[2], window, stride):
                patch = image[..., d:d+window, h:h+window, w:w+window]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=image.is_cuda):
                    mean = model.encode(patch)[0].float()
                loc = (slice(None), slice(None), slice(d//4, d//4+mean.shape[-3]),
                       slice(h//4, h//4+mean.shape[-2]), slice(w//4, w//4+mean.shape[-1]))
                weight = _weight(mean.shape[-3:], image.device)[None, None]
                out[loc] += mean * weight
                count[loc[:1] + (slice(None),) + loc[2:]] += weight
    return out / count.clamp_min(1e-6)


@torch.inference_mode()
def decode_volume(model, latent: torch.Tensor, window: int = 24, stride: int = 16):
    """Decode a complete [B,4,D,H,W] latent with matched overlap blending."""
    if latent.ndim != 5 or latent.shape[1] != 4:
        raise ValueError("Expected four-channel MAISI latent")
    shape = latent.shape[-3:]
    out = torch.zeros((latent.shape[0], 1, *(n * 4 for n in shape)), device=latent.device)
    count = torch.zeros_like(out)
    for d in _starts(shape[0], window, stride):
        for h in _starts(shape[1], window, stride):
            for w in _starts(shape[2], window, stride):
                patch = latent[..., d:d+window, h:h+window, w:w+window]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=latent.is_cuda):
                    image = model.decode(patch).float()
                loc = (slice(None), slice(None), slice(d*4, d*4+image.shape[-3]),
                       slice(h*4, h*4+image.shape[-2]), slice(w*4, w*4+image.shape[-1]))
                weight = _weight(image.shape[-3:], latent.device)[None, None]
                out[loc] += image * weight
                count[loc] += weight
    return out / count.clamp_min(1e-6)
