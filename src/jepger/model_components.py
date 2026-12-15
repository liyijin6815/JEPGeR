"""Shared encoder, report conditioning, and geometry operators."""

import math

import torch
from torch import nn
from torch.nn import functional as F


MAP_GRID = (12, 16, 14)


def posterior_ventricle_span(logits, x_mm, y_mm, valid):
    """Differentiable lateral span of the posterior class-4 probability in axial slabs."""
    nx, ny, _ = logits.shape[-3:]
    x = F.interpolate(x_mm[:, None], nx, mode="linear", align_corners=False)[:, :, :, None, None]
    y = F.interpolate(y_mm[:, None], ny, mode="linear", align_corners=False)[:, :, None, :, None]
    sides = torch.cat((x < -4, x > 4), dim=1)
    occupancy = logits.float().softmax(1)[:, 4:5].square() * sides * (y < 0) * valid
    mass = occupancy.sum((2, 3))
    center = (occupancy * x).sum((2, 3)) / mass.clamp_min(1e-6)
    variance = (occupancy * (x - center[:, :, None, None, :]).square()).sum((2, 3)) / mass.clamp_min(1e-6)
    span = (12 * variance + 1e-6).sqrt()
    weights = mass.square()
    return (span * weights).sum(-1) / weights.sum(-1).clamp_min(1e-6)


def width_fields(probabilities, widths, active, x_mm, y_mm):
    """Render left/right priors with the requested lateral Gaussian FWHM in mm."""
    x = x_mm[:, None, :, None, None]
    y = y_mm[:, None, None, :, None]
    z = 3.2 * torch.arange(probabilities.shape[-1], device=probabilities.device)[None, None, None, None, :]
    sides = torch.cat((x < -4, x > 4), dim=1)
    support = probabilities[:, 4:5].float().square() * sides * (y < 0)
    axes = (x, y, z)
    spatial = (2, 3, 4)
    mass = support.sum(spatial, keepdim=True).clamp_min(1e-6)
    centered = tuple(axis - (support * axis).sum(spatial, keepdim=True) / mass for axis in axes)
    dx, dy, dz = (axis.square() for axis in centered)
    lateral = 4 * math.log(2) * dx / widths.clamp_min(1)[:, :, None, None, None].square()
    posterior, axial = ((support * distance).sum(spatial, keepdim=True).div(mass).clamp_min(3.2 ** 2)
                        for distance in (dy, dz))
    return torch.exp(-lateral - .5 * (dy / posterior + dz / axial)) * sides * active[:, :, None, None, None]


def position_grid(shape, device):
    axes = [torch.linspace(-1, 1, n, device=device) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def zero_linear(in_features, out_features):
    layer = nn.Linear(in_features, out_features)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class SelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, valid):
        batch, tokens, dim = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :] if valid is not None else None)
        return self.proj(result.transpose(1, 2).reshape(batch, tokens, dim))


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim)
        self.adaln = nn.Sequential(nn.Linear(dim, 128), nn.SiLU(), zero_linear(128, 6 * dim))

    def forward(self, x, context, valid, layout=None):
        if context is None:
            # The clean EMA encoder retains the pretrained ViT residual path.
            x = x + self.attn(self.norm1(x), valid)
            return x + self.mlp(self.norm2(x))

        attn_shift, attn_scale, attn_gate, mlp_shift, mlp_scale, mlp_gate = self.adaln(context).unsqueeze(1).chunk(6, -1)
        h = self.norm1(x)
        if layout is not None:
            # Spatial FiLM follows normalization, then global AdaLN and its residual gate.
            scale, shift = layout
            h = h * (1 + scale) + shift
        attention = self.attn(h * (1 + attn_scale) + attn_shift, valid)
        x = x + attention * attn_gate
        h = self.norm2(x)
        if layout is not None:
            h = h * (1 + scale) + shift
        residual = self.mlp(h * (1 + mlp_scale) + mlp_shift)
        return x + residual * mlp_gate


class CrossAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x, context, valid=None):
        memory = self.memory_norm(context)
        return x + self.attention(self.norm(x), memory, memory,
                                  key_padding_mask=None if valid is None else ~valid,
                                  need_weights=False)[0]


class Encoder(nn.Module):
    def __init__(self, dim, heads, depth, patch):
        super().__init__()
        self.patch = patch
        self.tokenizer = nn.Conv3d(4, dim, kernel_size=patch, stride=patch)
        self.position = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)

    def tokenize(self, latent, hidden=None):
        pads = [(-n) % self.patch for n in reversed(latent.shape[-3:])]
        volume = self.tokenizer(F.pad(latent, (0, pads[0], 0, pads[1], 0, pads[2])))
        tokens = volume.flatten(2).transpose(1, 2)
        if hidden is not None:
            tokens = torch.where(hidden[..., None], self.mask_token.to(tokens.dtype), tokens)
        position = self.position(position_grid(volume.shape[-3:], volume.device))
        return tokens + position, volume.shape[-3:]

    def forward(self, tokens, context=None, layout=None, valid=None):
        for index, block in enumerate(self.blocks):
            injection = None if layout is None else layout[index]
            if torch.is_tensor(injection):
                tokens = tokens + injection
                injection = None
            tokens = block(tokens, context, valid, injection)
        return self.norm(tokens)

    def initialize_brainiac(self, path):
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as weights:
            for index, block in enumerate(self.blocks):
                pretrained = {key: weights.get_tensor(f"encoder.blocks.{index}.{key}")
                              for key in block.state_dict() if not key.startswith("adaln.")}
                missing, unexpected = block.load_state_dict(pretrained, strict=False)
                if unexpected or set(missing) != {f"adaln.{j}.{k}" for j in (0, 2) for k in ("weight", "bias")}:
                    raise ValueError("BrainIAC block transfer did not match the V9 encoder")


class Condition(nn.Module):
    def __init__(self, dim, heads, map_grid, upsample=False):
        super().__init__()
        self.map_grid = tuple(map_grid)
        self.text = nn.Sequential(nn.Linear(2560, 1024), nn.GELU(), nn.Linear(1024, dim), nn.LayerNorm(dim))
        self.age = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.sequence = nn.Embedding(2, dim)
        self.width = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.side = nn.Parameter(torch.randn(2, dim) * .02)
        self.unknown = nn.Parameter(torch.randn(2, dim) * .02)
        self.null_width = nn.Parameter(torch.randn(2, dim) * .02)
        self.pool_queries = nn.Parameter(torch.randn(1, 4, dim) * .02)
        self.pool = CrossAttention(dim, heads)
        self.pool_head = nn.Sequential(nn.LayerNorm(dim * 4), nn.Linear(dim * 4, dim))
        self.register_buffer("layout_coordinates", position_grid(map_grid, "cpu"), persistent=False)
        self.map_query = nn.Parameter(torch.randn(1, math.prod(map_grid), dim) * .02)
        self.map_position = nn.Linear(3, dim)
        self.map_decoder = CrossAttention(dim, heads)
        self.map_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                      nn.Linear(dim, 32 if upsample else 8))
        self.map_upsample = nn.Conv3d(32, 8, 3, padding=1) if upsample else None

    def forward(self, text, age, sequence, widths, known, use_text, use_width, text_valid=None):
        numeric = self.width(((widths - 10) / 8).unsqueeze(-1)) + self.side
        width = torch.where(known[..., None], numeric, self.unknown)
        width = torch.where(use_width[:, None, None], width, self.null_width)
        metadata = torch.cat((self.age(age).unsqueeze(1), self.sequence(sequence).unsqueeze(1), width), dim=1)
        context = torch.cat((metadata, self.text(text)), dim=1)
        report_valid = use_text[:, None].expand(-1, text.shape[1])
        if text_valid is not None:
            report_valid = report_valid & text_valid
        valid = torch.cat((torch.ones_like(metadata[..., 0], dtype=torch.bool), report_valid), dim=1)
        query = self.pool_queries.expand(len(age), -1, -1)
        pooled = self.pool_head(self.pool(query, context, valid).flatten(1))
        spatial = self.map_query + self.map_position(self.layout_coordinates)
        decoded = self.map_decoder(spatial + pooled[:, None], context, valid)
        volume = self.map_head(decoded).transpose(1, 2).reshape(len(age), -1, *self.map_grid)
        if self.map_upsample is not None:
            volume = self.map_upsample(F.interpolate(volume, scale_factor=2, mode="trilinear", align_corners=False))
        return context, valid, pooled, volume.float()


class LayoutModulation(nn.Module):
    def __init__(self, dim, patch, depth):
        super().__init__()
        self.patch = patch
        self.projections = nn.ModuleList(zero_linear(10, 2 * dim) for _ in range(depth))

    def forward(self, layout, enabled, strength):
        pad = [part for n in reversed(layout.shape[-3:]) for part in (0, (-n) % self.patch)]
        volume = F.avg_pool3d(F.pad(layout, pad), kernel_size=self.patch, stride=self.patch)
        tokens = volume.flatten(2).transpose(1, 2)
        mask = enabled[:, None, None].to(tokens.dtype) * strength
        return [(projection(tokens) * mask).chunk(2, dim=-1) for projection in self.projections]


def sigreg(prediction, generator=None):
    """Match randomized one-dimensional characteristic functions to N(0,1)."""
    directions = F.normalize(torch.randn(prediction.shape[1], 64, device=prediction.device,
                                         generator=generator), dim=0)
    projections = prediction.float() @ directions
    frequencies = torch.linspace(0, 3, 9, device=prediction.device)
    angle = projections.float().unsqueeze(-1) * frequencies
    gaussian = (-frequencies.square() / 2).exp()
    discrepancy = (angle.cos().mean(0) - gaussian).square() + angle.sin().mean(0).square()
    return (discrepancy * gaussian).mean()


def layout_target(seg, validity, shape):
    valid = F.adaptive_avg_pool3d(validity.float(), shape)
    target = F.adaptive_avg_pool3d(seg.float() * validity, shape) / valid.clamp_min(1e-6)
    return target, valid


def layout_loss(logits, target, valid):
    labels = logits.new_tensor([.35, 1., 1., 1., 2.5, 1.5, 1.5, 1.5]).view(1, -1, 1, 1, 1)
    ce = -(labels * target * logits.log_softmax(1)).sum(1, keepdim=True)
    ce = (ce * valid).flatten(1).sum(1) / ((labels * target * valid).flatten(1).sum(1).clamp_min(1e-6))
    probability = logits.softmax(1)[:, 1:]
    label = target[:, 1:]
    intersection = (probability * label * valid).sum((2, 3, 4))
    total = ((probability + label) * valid).sum((2, 3, 4))
    dice = (2 * intersection + 1e-5) / (total + 1e-5)
    return ce + 1 - dice.mean(1)
