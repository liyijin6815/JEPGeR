"""Training objective and EMA update used by the full JEPGeR model."""

import torch
from torch.nn import functional as F

from .model_components import layout_loss, layout_target, posterior_ventricle_span, sigreg


CONFIG = {"enc_depth": 8, "depth": 8, "dim": 768, "heads": 12, "patch": 4,
          "fine_channels": 48, "mid_channels": 96}


TIME_LOCATION = .5


TIME_SCALE = 1.


GRADIENT_WEIGHT = .03


def flow_path(z, noise, t):
    """直线条件流：时间0是高斯噪声，时间1是图像潜变量。"""
    t = t.reshape(-1, 1, 1, 1, 1)
    return (1 - t) * noise + t * z, z - noise


def ema_update(teacher, model, decay):
    with torch.no_grad():
        torch._foreach_lerp_(list(teacher.parameters()), list(model.parameters()), 1 - decay)


def patch_mask(valid, patch):
    return F.max_pool3d(valid.float(), patch, stride=patch, ceil_mode=True).bool()


def expanded_mask(tokens, grid, patch, shape):
    mask = tokens.view(len(tokens), 1, *grid)
    for dim in (2, 3, 4):
        mask = mask.repeat_interleave(patch, dim=dim)
    return mask[..., :shape[0], :shape[1], :shape[2]]


def abnormal_field(seg, x_mm, severity):
    shape = (slice(None), slice(None), None, None, None)
    classes = (seg * severity[:, :8][shape]).sum(1, keepdim=True)
    left = x_mm[:, None, :, None, None] < 0
    lateral = torch.where(left, severity[:, 8, None, None, None, None],
                          severity[:, 9, None, None, None, None])
    return torch.maximum(classes, seg[:, 4:5] * lateral)


def endpoint_gradient(residual, time, visible):
    endpoint_error = residual * (1 - time[:, None, None, None, None])
    total = residual.new_zeros(())
    for dimension in (2, 3, 4):
        before = visible.narrow(dimension, 0, visible.size(dimension) - 1)
        after = visible.narrow(dimension, 1, visible.size(dimension) - 1)
        valid = before & after
        difference = endpoint_error.diff(dim=dimension).abs().mean(1, keepdim=True)
        total = total + (difference * valid).sum() / valid.sum().clamp_min(1)
    return total / 3


def objective(batch, model, teacher, *, training, generator=None, ablation="full"):
    z, seg, x, targets, known, severity, text, age, sequence, valid_voxels, text_valid, y = batch[:12]
    size, device = len(z), z.device
    draw = torch.rand(size, device=device, generator=generator)
    text_on = draw >= .10 if training else torch.ones_like(draw, dtype=torch.bool)
    width_on = draw >= .30 if training else text_on
    layout_on = torch.rand(size, device=device, generator=generator) >= .10 if training else text_on
    gaussian = torch.randn(size, device=device, generator=generator)
    times = (TIME_LOCATION + TIME_SCALE * gaussian).sigmoid()
    noise = torch.randn(z.shape, device=device, generator=generator)
    noisy, expected = flow_path(z, noise, times)
    grid_mask = patch_mask(valid_voxels, CONFIG["patch"])
    valid_tokens = grid_mask.flatten(1)
    hidden = (torch.rand(valid_tokens.shape, device=device, generator=generator) < .15) & valid_tokens
    if ablation in ("no_jepa_training", "no_jepa"):
        # Consume the same draws, but keep every valid input voxel visible.
        hidden = torch.zeros_like(hidden)
        visible = valid_voxels
    else:
        visible = expanded_mask(valid_tokens & ~hidden, grid_mask.shape[-3:], CONFIG["patch"], z.shape[-3:]) & valid_voxels

    def spatial_sum(tensor):
        return tensor.flatten(1).sum(1)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        velocity, prediction, logits = model(
            noisy, times, text, age, sequence, targets, known, text_on, width_on, text_valid, hidden, valid_tokens,
            axes=(x, y), use_layout=layout_on, valid_voxels=valid_voxels)
        roi = abnormal_field(seg.float(), x, severity) * text_on.view(size, 1, 1, 1, 1)
        weights = (1 + roi) * visible
        residual = velocity - expected
        squared = residual.square().mean(1, keepdim=True)
        fm = (spatial_sum(squared * weights) / spatial_sum(weights).clamp_min(1)).mean()
        fm_raw = (spatial_sum(squared * visible) / spatial_sum(visible).clamp_min(1)).mean()
        gradient = endpoint_gradient(residual, times, visible)

        layout = width_loss = width_abs = active_count = fm.new_zeros(())
        if ablation != "no_layout":
            labels, map_valid = layout_target(seg, valid_voxels, logits.shape[-3:])
            layout = layout_loss(logits, labels, map_valid).mean()
            estimate = posterior_ventricle_span(logits, x, y, map_valid)
            active = known & width_on[:, None]
            active_count = active.sum()
            width_abs = ((estimate - targets).abs() * active).sum()
            width_loss = width_abs / active_count.clamp_min(1)
        if prediction is None and ablation != "no_jepa":
            raise ValueError("Only the complete JEPA ablation removes the prediction head")
        vectors = None if prediction is None else prediction[valid_tokens]
        vector_count = int(valid_tokens.sum()) if vectors is None else len(vectors)
        if vector_count > 2048:
            indices = torch.randperm(vector_count, device=device, generator=generator)[:2048]
            if vectors is not None:
                vectors = vectors[indices]
        if teacher is None:
            jepa = fm.new_zeros(())
            if ablation == "no_teacher_loss":
                reg = sigreg(vectors, generator)
            else:
                # Preserve the full model's per-rank noise stream for later updates.
                channels = CONFIG["dim"] if prediction is None else prediction.shape[-1]
                torch.randn(channels, 64, device=device, generator=generator)
                reg = fm.new_zeros(())
        else:
            with torch.no_grad():
                target_tokens, _ = teacher.tokenize(z)
                target = teacher(target_tokens, valid=valid_tokens).float()
            error = F.smooth_l1_loss(prediction, target, reduction="none").mean(-1)
            supervised = valid_tokens & text_on[:, None]
            semantic_weight = supervised * (.2 + .8 * (1 - times).square())[:, None]
            jepa = (error * semantic_weight).sum() / supervised.sum().clamp_min(1)
            reg = sigreg(vectors, generator)
        loss = fm + .65 * layout + .56 * width_loss / 8 + .2 * (jepa + .25 * reg) + GRADIENT_WEIGHT * gradient

    values = torch.stack((loss, fm, fm_raw, layout, width_loss, jepa, reg, gradient, width_abs, active_count))
    return loss, values.detach(), logits.detach(), None if training or vectors is None else vectors.detach()
