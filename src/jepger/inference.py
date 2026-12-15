"""Load the published JEPGeR inference assets and sample on the atlas grid."""

import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .codec import decode_volume, load_vae
from .model import DESIGN, V10
from .report import clean_pair, encode_pair, report_targets
from .text_encoder import QwenTextEncoder

MODALITY_ID = {"BTFE": 0, "TSE": 1}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def output_grid(config):
    metadata = read_json(config)
    shape = metadata["shape"]
    affine = np.array(metadata["affine"], dtype=np.float64)
    if len(shape) != 3 or nib.aff2axcodes(affine) != ("R", "A", "S") or not np.allclose(
            nib.affines.voxel_sizes(affine), .8, atol=1e-5):
        raise ValueError("Generation requires the 0.8-mm RAS atlas grid")
    pads = [(-n) % 8 for n in shape]
    crop = tuple(slice(p // 2, n + p // 2) for n, p in zip(shape, pads))
    latent_shape = tuple((n + p) // 4 for n, p in zip(shape, pads))
    padded = affine.copy()
    padded[:3, 3] -= affine[:3, :3] @ np.array([c.start for c in crop])
    return crop, latent_shape, affine, padded


def validate_report(row):
    for name in ("findings", "diagnosis"):
        if not isinstance(row.get(name), str):
            raise ValueError(f"{name} must be a string")
    if not (row["findings"].strip() or row["diagnosis"].strip()):
        raise ValueError("Supply findings or a diagnostic impression")
    if row.get("sequence") not in MODALITY_ID:
        raise ValueError("sequence must be TSE or BTFE")
    age = row.get("gestational_age_weeks")
    if type(age) not in (int, float) or not 18 <= age < 43:
        raise ValueError("gestational_age_weeks must be a number in [18, 43)")
    if "width_mm_left_right" in row:
        values = row["width_mm_left_right"]
        if not isinstance(values, list) or len(values) != 2 or any(
                value is not None and (type(value) not in (int, float) or not np.isfinite(value) or value <= 0)
                for value in values):
            raise ValueError("Give left and right widths in millimeters, with null for missing sides")


def width_condition(row):
    if "width_mm_left_right" not in row:
        widths, known, _ = report_targets(row["findings"], row["diagnosis"])
        return widths, known
    values = row["width_mm_left_right"]
    return torch.tensor([0. if value is None else float(value) for value in values]), torch.tensor(
        [value is not None for value in values], dtype=torch.bool)


def verify_weights(directory):
    digests = {name: digest for digest, name in
               (line.split() for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines())}
    for name in ("jepger_100k_ema.pt", "maisi_fetal_vae.pt"):
        with (directory / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if digests.get(name) != actual:
            raise ValueError(f"SHA-256 mismatch for {name}. Fetch the project weights with Git LFS.")


SIDES = ("left", "right")


CFG = (2., 1.)


GUIDANCE = "linear-to-neutral-at-half"


def guidance_weights(cfg, time, schedule, layout_cfg):
    progress = max(0., 1. - 2. * time) if schedule == GUIDANCE else 1.
    text, width = (1. + (gain - 1.) * progress for gain in cfg)
    layout_delta = (layout_cfg - 1.) * progress
    return (1. - text, text - width, width + layout_delta, -layout_delta)


def select_condition_batch(condition, indices):
    if torch.is_tensor(condition):
        return condition[indices]
    if condition is None:
        return None
    return type(condition)(select_condition_batch(part, indices) for part in condition)


def save_volume(data, affine, path):
    if not np.isfinite(data).all():
        raise FloatingPointError(f"Nonfinite generated {path.name}")
    nib.save(nib.Nifti1Image(data, affine), path)


def anatomical_x(geometry, size, device=None):
    affine = torch.as_tensor(geometry["padded_affine"], device=device)
    if not torch.allclose(affine[0, :3], affine.new_tensor([0.8, 0, 0]), atol=1e-4):
        raise ValueError("Expected an axis-aligned 0.8-mm RAS grid")
    x = affine[0, 3] + affine[0, 0] * (torch.arange(size, device=device) * 4 + 1.5)
    if not (x.min() < 0 < x.max()):
        raise ValueError("RAS atlas midline is outside the latent grid")
    return x


def anatomical_y(geometry, size, device=None):
    affine = torch.as_tensor(geometry["padded_affine"], device=device)
    return affine[1, 3] + affine[1, 1] * (torch.arange(size, device=device) * 4 + 1.5)


class WidthHead(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(5, channels, 3, stride=2, padding=1),
            nn.GroupNorm(4, channels), nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels), nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1), nn.SiLU(),
        )
        self.queries = nn.Parameter(torch.randn(2, channels) * 0.1)
        self.measure = nn.ModuleList(nn.Sequential(nn.Linear(channels, channels), nn.SiLU(),
                                                   nn.Linear(channels, 1)) for _ in range(2))

    def forward(self, z, x_mm):
        width_axis = x_mm[:, None, :, None, None].expand_as(z[:, :1]) / 70
        features = self.features(torch.cat((z, width_axis), dim=1))
        raw = torch.einsum("bcdhw,sc->bsdhw", features, self.queries).float()
        axis = x_mm[:, ::2]
        allowed = torch.stack((axis < 0, axis >= 0), dim=1)[:, :, :, None, None]
        logits = raw.masked_fill(~allowed, -1e4)
        attention = logits.flatten(2).softmax(-1).view_as(logits)
        pooled = torch.einsum("bsdhw,bcdhw->bsc", attention.to(features.dtype), features)
        mm = 8 + torch.cat([layer(pooled[:, side]) for side, layer in enumerate(self.measure)], dim=1)
        return mm.float(), attention


class Generator:
    def __init__(self, weights, text_encoder, vae_config, *, device, cfg=CFG, layout_cfg=1.):
        self.device = torch.device(device)
        self.cfg = cfg
        self.guidance_schedule = GUIDANCE
        self.layout_cfg = layout_cfg
        self.export_report_attention = False
        verify_weights(weights)
        saved = torch.load(weights / "jepger_100k_ema.pt", map_location="cpu", weights_only=True, mmap=True)
        if saved["design"] != DESIGN:
            raise ValueError("Expected a JEPGeR EMA checkpoint")
        self.step = saved["step"]
        self.age_stats = saved["age_normalization"]
        self.latent_stats = {key: value.to(self.device) for key, value in saved["normalization"].items()}
        self.model = V10(**saved["model_config"])
        self.model.load_state_dict(saved["ema"], strict=True)
        self.model = self.model.to(self.device).eval()
        torch.nn.utils.convert_conv3d_weight_memory_format(self.model, torch.channels_last_3d)
        self.width = WidthHead()
        self.width.load_state_dict(saved["width_head"], strict=True)
        self.width = self.width.to(self.device).eval()
        self.vae = load_vae(vae_config, weights / "maisi_fetal_vae.pt", self.device)
        self.encoder = QwenTextEncoder(str(text_encoder), str(self.device), batch_size=8)

    def branch_conditions(self, embedding, widths, known, weeks, sequence, shape, branches, count, axes):
        age = (float(weeks) - self.age_stats["mean"]) / self.age_stats["std"]
        device = self.device
        branch = torch.tensor(branches, device=device).repeat_interleave(count)
        size = len(branch)
        return self.model.prepare(
            embedding[None].expand(size, -1, -1).to(device), torch.full((size, 1), age, device=device),
            torch.full((size,), MODALITY_ID[sequence], device=device, dtype=torch.long),
            widths[None].expand(size, -1).to(device), known[None].expand(size, -1).to(device),
            branch >= 1, branch >= 2, shape, axes=tuple(axis[None].expand(size, -1) for axis in axes),
            use_layout=branch != 3)


    def guided(self, latent, time, condition, branches):
        active = [position for position, (index, weight) in enumerate(branches)
                  if weight or (self.export_report_attention and index < 2)]
        if len(active) != len(branches):
            batch = len(latent)
            start, stop = active[0], active[-1] + 1
            if stop - start == len(active):
                indices = slice(start * batch, stop * batch)
            else:
                offsets = torch.tensor(active, device=latent.device)[:, None] * batch
                indices = (offsets + torch.arange(batch, device=latent.device)).flatten()
            condition = select_condition_batch(condition, indices)
            branches = [branches[position] for position in active]
        count = len(branches)
        inputs = latent if count == 1 else latent.repeat(count, 1, 1, 1, 1)
        pieces = self.model.flow(inputs, time.expand(len(inputs)), condition).chunk(count)
        velocity = sum(piece * weight for piece, (_, weight) in zip(pieces, branches) if weight)
        change = None
        if self.export_report_attention:
            by_index = {i: piece for (i, _), piece in zip(branches, pieces)}
            change = by_index[1] - by_index[0]
        return velocity, change


    @torch.inference_mode()
    def sample(self, embedding, widths, known, age, sequence, grid, steps, seeds, *, cfg=None):
        _, shape, _, padded = grid
        device = self.device
        cfg = self.cfg if cfg is None else cfg
        if self.layout_cfg != 1. and self.model.layout_modulation is None:
            raise ValueError("Layout CFG requires spatial modulation trained with layout dropout")
        peak = guidance_weights(cfg, 0., self.guidance_schedule, self.layout_cfg)
        tail = guidance_weights(cfg, 1., self.guidance_schedule, self.layout_cfg)
        ids = [i for i in range(4) if peak[i] or tail[i] or (self.export_report_attention and i < 2)]
        noise = [torch.randn((4, *shape), device=device,
                             generator=torch.Generator(device=device).manual_seed(seed)) for seed in seeds]
        latent = torch.stack(noise)
        heat = torch.zeros_like(latent[:, :1]) if self.export_report_attention else None
        delta = 1. / steps
        geometry = {"padded_affine": padded.tolist()}
        x = anatomical_x(geometry, shape[0], device)
        y = anatomical_y(geometry, shape[1], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            condition = self.branch_conditions(embedding, widths, known, age, sequence, shape,
                                               ids, len(seeds), (x, y))
            layout_index = max(i for i, branch in enumerate(ids) if peak[branch] or tail[branch]) * len(seeds)
            layout = condition[3][layout_index:layout_index+1].softmax(1)
            for index in range(steps):
                start, end = index * delta, (index + 1) * delta
                t = torch.tensor(start, device=device)
                first_weights = guidance_weights(cfg, start, self.guidance_schedule, self.layout_cfg)
                second_weights = guidance_weights(cfg, end, self.guidance_schedule, self.layout_cfg)
                first, change = self.guided(latent, t, condition, [(i, first_weights[i]) for i in ids])
                second, _ = self.guided(latent + delta * first, t + delta, condition,
                                        [(i, second_weights[i]) for i in ids])
                latent = latent + (0.5 * delta) * (first + second)
                if heat is not None:
                    heat += change.square().mean(dim=1, keepdim=True).sqrt() * delta
            estimates, location = self.width(latent, x[None].expand(len(seeds), -1))
        if not torch.isfinite(latent).all() or not torch.isfinite(estimates).all():
            raise FloatingPointError("Nonfinite final candidate latent or width")
        return latent, heat, layout, estimates, location


    @torch.inference_mode()
    def export(self, decoded, heat, layout, location, grid, path, metadata, *, save_spatial_aux=True):
        crop, _, affine, _ = grid
        shape = decoded.shape[-3:]
        image = decoded[0, 0][crop].clamp(0, 1).cpu().numpy()
        label = F.interpolate(layout, size=shape, mode="trilinear", align_corners=False).argmax(1)[0][crop]
        path.mkdir(parents=True, exist_ok=False)
        save_volume(image, affine, path / "mri.nii.gz")
        if heat is not None:
            field = F.interpolate(heat, size=shape, mode="trilinear", align_corners=False)[0, 0][crop].cpu().numpy()
            save_volume(field, affine, path / "report_attention.nii.gz")
        save_volume(label.cpu().numpy().astype(np.uint8), affine, path / "predicted_layout.nii.gz")
        if save_spatial_aux:
            attention = F.interpolate(location, size=shape, mode="trilinear", align_corners=False)[0]
            cropped = attention[(slice(None), *crop)].movedim(0, -1).cpu().numpy()
            save_volume(cropped, affine, path / "ventricle_attention.nii.gz")
            np.savez_compressed(path / "layout_probabilities.npz", probabilities=layout[0].cpu().numpy(),
                                padded_voxel_shape=np.asarray(shape), crop_start=[c.start for c in crop],
                                mri_affine=affine)
        write_json(path / "result.json", metadata)

    @torch.inference_mode()
    def generate(self, report, grid, steps, seed, output):
        widths, known = width_condition(report)
        embedding = encode_pair(self.encoder, clean_pair(report["findings"], report["diagnosis"]))
        latent, heat, layout, estimates, location = self.sample(
            embedding, widths, known, report["gestational_age_weeks"], report["sequence"], grid, steps, [seed])
        decoded = decode_volume(self.vae, latent * self.latent_stats["std"] + self.latent_stats["mean"])
        metadata = {
            "step": self.step, "seed": seed, "heun_steps": steps,
            "sequence": report["sequence"], "gestational_age_weeks": report["gestational_age_weeks"],
            "text_cfg": self.cfg[0], "width_cfg": self.cfg[1], "layout_cfg": self.layout_cfg,
            "guidance_schedule": self.guidance_schedule,
            "requested_widths_mm": {side: float(value) for side, value, active in zip(SIDES, widths, known) if active},
            "estimated_widths_mm_left_right": estimates[0].cpu().tolist(),
        }
        self.export(decoded, heat, layout, location, grid, output, metadata)
