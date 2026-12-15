"""JEPA flow with a fine-grid U-Net shell and one numeric-geometry route."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .model_components import (
    MAP_GRID, Block, Condition, CrossAttention, Encoder, LayoutModulation, width_fields, zero_linear,
)

DESIGN = "v10-geometry-routed-jepa-unet"
ABLATIONS = ("keep_geometry_text", "no_shell", "no_fine_inject", "no_jepa_loss", "no_repr_mod", "no_layout",
             "no_teacher_loss", "no_jepa_training", "no_jepa")


def resize(x, shape):
    return F.interpolate(x, size=shape, mode="trilinear", align_corners=False)


def zero_conv(inputs, outputs):
    projection = nn.Conv3d(inputs, outputs, 1)
    nn.init.zeros_(projection.weight)
    nn.init.zeros_(projection.bias)
    return projection


class GeometryCondition(Condition):
    """Only the layout decoder sees numeric width tokens."""

    def forward(self, text, age, sequence, widths, known, use_text, use_width, text_valid=None):
        numeric = self.width(((widths - 10) / 8).unsqueeze(-1)) + self.side
        width = torch.where(known[..., None], numeric, self.unknown)
        width = torch.where(use_width[:, None, None], width, self.null_width)
        metadata = torch.cat((self.age(age).unsqueeze(1), self.sequence(sequence).unsqueeze(1)), dim=1)
        report = self.text(text)
        report_valid = use_text[:, None].expand(-1, text.shape[1])
        if text_valid is not None:
            report_valid = report_valid & text_valid

        context = torch.cat((metadata, report), dim=1)
        valid = torch.cat((torch.ones_like(metadata[..., 0], dtype=torch.bool), report_valid), dim=1)
        geometry_context = torch.cat((metadata, width, report), dim=1)
        geometry_valid = torch.cat((valid[:, :2], torch.ones_like(valid[:, :2]), report_valid), dim=1)
        query = self.pool_queries.expand(len(age), -1, -1)
        pooled = self.pool_head(self.pool(query, context, valid).flatten(1))
        geometry_pooled = self.pool_head(self.pool(query, geometry_context, geometry_valid).flatten(1))
        spatial = self.map_query + self.map_position(self.layout_coordinates)
        decoded = self.map_decoder(spatial + geometry_pooled[:, None], geometry_context, geometry_valid)
        volume = self.map_head(decoded).transpose(1, 2).reshape(len(age), -1, *self.map_grid)
        native = self.map_upsample(F.interpolate(volume, scale_factor=2, mode="trilinear", align_corners=False))
        return context, valid, pooled, native.float()


class TimeResidual(nn.Module):
    def __init__(self, channels, context_dim):
        super().__init__()
        self.first = nn.Conv3d(channels, channels, 3, padding=1)
        self.first_norm = nn.GroupNorm(8, channels)
        self.time = nn.Linear(context_dim, 2 * channels)
        self.second = nn.Conv3d(channels, channels, 3, padding=1)
        self.second_norm = nn.GroupNorm(8, channels)

    def forward(self, features, code):
        residual = self.first_norm(self.first(features))
        scale, shift = self.time(F.silu(code)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        residual = F.silu(residual * (1 + scale) + shift)
        return features + F.silu(self.second_norm(self.second(residual)))


class ShellEncoder(nn.Module):
    def __init__(self, dim, fine_channels, mid_channels):
        super().__init__()
        self.stem = nn.Conv3d(4, fine_channels, 3, padding=1)
        self.fine = TimeResidual(fine_channels, dim)
        self.down = nn.Conv3d(fine_channels, mid_channels, 3, stride=2, padding=1)
        self.mid = TimeResidual(mid_channels, dim)

    def forward(self, latent, code):
        skip1 = self.fine(self.stem(latent), code)
        skip2 = self.mid(self.down(skip1), code)
        return skip1, skip2


class DecoderLevel(nn.Module):
    def __init__(self, input_channels, skip_channels, output_channels, dim):
        super().__init__()
        self.upsample = nn.Conv3d(input_channels, output_channels, 3, padding=1)
        self.fusion = zero_conv(output_channels + skip_channels, output_channels)
        self.film = zero_conv(10, 2 * output_channels)
        self.residual = TimeResidual(output_channels, dim)

    def forward(self, volume, skip, layout, enabled, code):
        enlarged = F.interpolate(volume, scale_factor=2, mode="trilinear", align_corners=False)
        d, h, w = skip.shape[-3:]
        enlarged = enlarged[..., :d, :h, :w].contiguous(memory_format=torch.channels_last_3d)
        features = self.upsample(enlarged)
        features = features + self.fusion(torch.cat((features, skip), dim=1))
        return self.refine(features, layout, enabled, code)

    def refine(self, features, layout, enabled, code):
        if self.film is not None:
            scale, shift = (self.film(layout) * enabled[:, None, None, None, None]).chunk(2, dim=1)
            features = features * (1 + scale) + shift
        return self.residual(features, code)


class UNetDecoder(nn.Module):
    def __init__(self, dim, fine_channels, mid_channels):
        super().__init__()
        self.input = nn.Conv3d(dim, 256, 1)
        self.mid = DecoderLevel(256, mid_channels, 128, dim)
        self.fine = DecoderLevel(128, fine_channels, 64, dim)
        self.output = nn.Conv3d(64, 4, 3, padding=1)

    def forward(self, tokens, grid, modulation, fine, mid, layout, enabled, code):
        volume = self.input(tokens.transpose(1, 2).reshape(len(tokens), -1, *grid))
        if modulation is not None:
            scale, shift = modulation.transpose(1, 2).reshape(len(tokens), 512, *grid).chunk(2, dim=1)
            volume = volume * (1 + scale) + shift
        # Keep the 3.2-mm condition unchanged. Each 6.4-mm cell averages its
        # corresponding two-voxel neighborhood rather than the coarse token grid.
        mid_layout = None if self.mid.film is None else F.avg_pool3d(
            layout, kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False)
        volume = self.mid(volume, mid, mid_layout, enabled, code)
        volume = self.fine(volume, fine, layout, enabled, code)
        return self.output(volume).float()


class InterpolatedLevel(DecoderLevel):
    def __init__(self, original):
        nn.Module.__init__(self)
        # Pointwise channel conversion commutes with interpolation. Spatial
        # refinement and geometry FiLM are the original V10 modules.
        self.channels = nn.Conv3d(original.upsample.in_channels, original.upsample.out_channels, 1)
        self.film = original.film
        self.residual = original.residual

    def forward(self, volume, shape, layout, enabled, code):
        d, h, w = shape
        enlarged = F.interpolate(self.channels(volume), scale_factor=2, mode="trilinear", align_corners=False)
        enlarged = enlarged[..., :d, :h, :w].contiguous(memory_format=torch.channels_last_3d)
        return self.refine(enlarged, layout, enabled, code)


class V10(nn.Module):
    def __init__(self, enc_depth=8, depth=8, patch=4, dim=768, heads=12, map_grid=MAP_GRID,
                 fine_channels=48, mid_channels=96, ablation="full"):
        super().__init__()
        if patch != 4 or depth % 2:
            raise ValueError("V10 requires patch=4 and an even predictor depth")
        self.patch = patch
        self.encoder = Encoder(dim, heads, enc_depth, patch)
        self.condition = GeometryCondition(dim, heads, map_grid, upsample=True)
        self.layout_modulation = LayoutModulation(dim, patch, enc_depth)
        self.layout_modulation_scale = 1.
        self.register_buffer("mean_layout", torch.zeros(1, 8, *(2 * n for n in map_grid)))
        self.predictor = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.fusion = CrossAttention(dim, heads)
        self.post_fusion = CrossAttention(dim, heads)
        self.time = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.semantic = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.representation_modulation = zero_linear(dim, 512)
        self.shell = ShellEncoder(dim, fine_channels, mid_channels)
        self.velocity = UNetDecoder(dim, fine_channels, mid_channels)
        if ablation not in ("full", *ABLATIONS):
            raise ValueError(f"Unknown V10 ablation: {ablation}")
        self.ablation = ablation
        if ablation == "no_repr_mod":
            self.representation_modulation = None
        if ablation in ("no_layout", "no_fine_inject"):
            self.velocity.mid.film = self.velocity.fine.film = None
        if ablation == "no_layout":
            self.layout_modulation = None
            self.layout_modulation_scale = 0.
            for name in ("width", "side", "unknown", "null_width", "map_query", "map_position",
                         "map_decoder", "map_head", "map_upsample"):
                getattr(self.condition, name).requires_grad_(False)
        if ablation == "no_shell":
            self.shell = None
            self.velocity.mid = InterpolatedLevel(self.velocity.mid)
            self.velocity.fine = InterpolatedLevel(self.velocity.fine)
        if ablation == "no_jepa":
            # Construct all original modules first to preserve initialization of
            # every retained parameter under the full model's random seed.
            self.semantic = None
            self.representation_modulation = None

    def prepare(self, text, age, sequence, widths, known, use_text, use_width, shape, text_valid=None,
                *, axes, use_layout=None):
        context, valid, pooled, logits = self.condition(text, age, sequence, widths, known,
                                                         use_text, use_width, text_valid)
        if self.layout_modulation is None:
            return context, valid, pooled, logits, None, None, None
        native = logits.softmax(1)
        fields = width_fields(resize(native, shape), widths, known & use_width[:, None], *axes)
        fine = torch.cat((resize(native - self.mean_layout, shape), fields), dim=1)
        enabled = torch.ones_like(use_text) if use_layout is None else use_layout
        spatial = self.layout_modulation(fine, enabled, self.layout_modulation_scale)
        return context, valid, pooled, logits, spatial, fine, enabled

    def online(self, noisy, time, condition, hidden=None, valid=None, valid_voxels=None):
        context, valid_context, pooled, _, spatial, fine, enabled = condition
        tokens, grid = self.encoder.tokenize(noisy, hidden)
        frequencies = torch.exp(torch.linspace(0, 7, 32, device=time.device))
        angles = time[:, None] * frequencies
        code = self.time(torch.cat((angles.sin(), angles.cos()), dim=-1)) + pooled

        shell_input = noisy
        if self.shell is not None and hidden is not None:
            cells = ~hidden if valid is None else valid & ~hidden
            visible = cells.view(len(noisy), 1, *grid)
            for axis in (2, 3, 4):
                visible = visible.repeat_interleave(self.patch, dim=axis)
            d, h, w = noisy.shape[-3:]
            visible = visible[..., :d, :h, :w]
            if valid_voxels is not None:
                visible = visible & valid_voxels
            shell_input = noisy * visible
        if self.shell is None:
            skip1 = noisy.shape[-3:]
            skip2 = tuple((size + 1) // 2 for size in skip1)
        else:
            skip1, skip2 = self.shell(shell_input.contiguous(memory_format=torch.channels_last_3d), code)

        tokens = self.encoder(tokens, code, spatial, valid)
        tokens = self.fusion(tokens, context, valid_context)
        representation = None
        for index, block in enumerate(self.predictor, 1):
            tokens = block(tokens, code, valid)
            if self.semantic is not None and index == len(self.predictor) // 2:
                representation = self.semantic(tokens).float()
        tokens = self.post_fusion(tokens, context, valid_context)
        modulation = None if self.representation_modulation is None else self.representation_modulation(representation)
        velocity = self.velocity(tokens, grid, modulation, skip1, skip2, fine, enabled, code)
        return velocity, representation

    def flow(self, noisy, time, condition):
        return self.online(noisy, time, condition)[0]

    def forward(self, noisy, time, text, age, sequence, widths, known, text_on, width_on,
                text_valid, hidden, valid, *, axes, use_layout=None, valid_voxels=None):
        condition = self.prepare(text, age, sequence, widths, known, text_on, width_on,
                                 noisy.shape[-3:], text_valid, axes=axes, use_layout=use_layout)
        velocity, representation = self.online(noisy, time, condition, hidden, valid, valid_voxels)
        return velocity, representation, condition[3]

    def target(self):
        return copy.deepcopy(self.encoder).eval().requires_grad_(False)
