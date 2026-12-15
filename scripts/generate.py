"""Generate a 3D fetal brain MRI volume from a report with JEPGeR."""

import argparse
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="JSON report and acquisition conditions")
    parser.add_argument("--output", type=Path, help="New directory for the generated files")
    parser.add_argument("--text-encoder", type=Path, default=ROOT / "models/Qwen3-Embedding-4B")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights", help="Directory with the two project weights")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--steps", type=int, default=50, help="Number of Heun steps")
    parser.add_argument("--text-cfg", type=float, default=2.)
    parser.add_argument("--width-cfg", type=float, default=1.)
    parser.add_argument("--layout-cfg", type=float, default=1.)
    parser.add_argument("--validate-only", action="store_true", help="Check the report and output grid without loading weights")
    args = parser.parse_args()

    if args.steps < 1 or any(not math.isfinite(v) or v < 0 for v in (args.text_cfg, args.width_cfg, args.layout_cfg)):
        parser.error("Heun steps must be positive and guidance gains finite and nonnegative")
    if not args.validate_only:
        if args.output is None or args.output.exists():
            parser.error("Provide an --output path that does not exist")
        if not args.text_encoder.is_dir():
            parser.error(f"Download Qwen3-Embedding-4B to {args.text_encoder}")

    import torch
    from jepger.inference import Generator, output_grid, read_json, validate_report, width_condition

    report = read_json(args.report)
    validate_report(report)
    grid = output_grid(ROOT / "configs/grid.json")
    if args.validate_only:
        width_condition(report)
        print("Report and output grid validated.")
        return

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Generation requires a CUDA GPU")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            parser.error("Generation requires a CUDA GPU with BF16 support")
        generator = Generator(args.weights, args.text_encoder, ROOT / "configs/maisi.json", device=device,
                              cfg=(args.text_cfg, args.width_cfg), layout_cfg=args.layout_cfg)
        generator.generate(report, grid, args.steps, args.seed, args.output)


if __name__ == "__main__":
    main()
