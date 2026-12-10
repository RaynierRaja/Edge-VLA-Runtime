#!/usr/bin/env python3
"""Export a patch-incremental Vision-Action ONNX model pair (FP32 & INT8)
for Edge-VLA-Runtime temporal pruning benchmarks.

Outputs in --out-dir:
  - patch_encoder_fp32.onnx / patch_encoder_int8.onnx: [N_active, 3, 16, 16] -> [N_active, 128]
  - action_head_fp32.onnx   / action_head_int8.onnx:   [1, 128] -> [1, 3]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic


class PatchEncoder(nn.Module):
    def __init__(self, emb_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, emb_dim, kernel_size=4, stride=1, padding=0),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.net(patches)


class ActionHead(nn.Module):
    def __init__(self, emb_dim: int = 128, num_actions: int = 3) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, num_actions),
        )

    def forward(self, pooled_emb: torch.Tensor) -> torch.Tensor:
        return self.head(pooled_emb)


def export_inline_and_quantize(
    model: nn.Module,
    dummy_in: torch.Tensor,
    input_name: str,
    output_name: str,
    dynamic_axes: dict[str, dict[int, str]],
    fp32_path: Path,
    int8_path: Path,
) -> None:
    torch.onnx.export(
        model.eval(),
        (dummy_in,),
        str(fp32_path),
        input_names=[input_name],
        output_names=[output_name],
        dynamic_axes=dynamic_axes,
        opset_version=18,
    )
    loaded = onnx.load(str(fp32_path), load_external_data=True)
    onnx.save_model(loaded, str(fp32_path), save_as_external_data=False)
    ext = Path(f"{fp32_path}.data")
    if ext.exists():
        ext.unlink()

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export patch-incremental VLA ONNX graphs.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/models"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    enc = PatchEncoder(emb_dim=128)
    head = ActionHead(emb_dim=128, num_actions=3)

    export_inline_and_quantize(
        enc,
        torch.randn(16, 3, 16, 16),
        "patches",
        "patch_embeddings",
        {"patches": {0: "n_active"}, "patch_embeddings": {0: "n_active"}},
        args.out_dir / "patch_encoder_fp32.onnx",
        args.out_dir / "patch_encoder_int8.onnx",
    )
    export_inline_and_quantize(
        head,
        torch.randn(1, 128),
        "pooled_emb",
        "action_logits",
        {},
        args.out_dir / "action_head_fp32.onnx",
        args.out_dir / "action_head_int8.onnx",
    )
    print(f"Exported FP32 and INT8 VLA ONNX models to {args.out_dir}")


if __name__ == "__main__":
    main()
