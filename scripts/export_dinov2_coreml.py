"""Export Meta stock DINOv2-Small (Apache-2.0) to Apple Core ML FP16 (iOS 17+ MLProgram)
with ANE-safe explicit 4D self-attention for 100% on-device localization.

This standalone exporter downloads Meta's pinned DINOv2-Small backbone from
``facebookresearch/dinov2`` at an immutable commit SHA, verifies SHA-256 digests
and byte sizes for both the source archive and pretrained weights before loading,
and bakes ImageNet normalization into the graph.

Inputs:
  rgb: float32 [1, 3, H, W] in [0, 1] (ImageNet normalization baked inside model)
Outputs:
  patch_tokens: float32 [1, (H/14)*(W/14), 384] L2-normalized dense patch descriptors
  cls_token:    float32 [1, 384] L2-normalized global descriptor
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import shutil
import stat
import tempfile
import time
from urllib.request import urlretrieve
import zipfile

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - allows --help without the optional runtime
    torch = None
    _HAS_TORCH = False

    class _MissingModule:
        pass

    class nn:  # type: ignore[no-redef]
        Module = _MissingModule

    F = None

PINNED = {
    "repository": "facebookresearch/dinov2",
    "revision": "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
    "archive_url_template": "https://github.com/facebookresearch/dinov2/archive/{revision}.zip",
    "archive": {
        "sha256": "04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48",
        "size": 3001681,
    },
    "weights": {
        "dinov2_vits14": {
            "filename": "dinov2_vits14_pretrain.pth",
            "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
            "sha256": "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
            "size": 88283115,
        },
        "dinov2_vits14_reg": {
            "filename": "dinov2_vits14_reg4_pretrain.pth",
            "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth",
            "sha256": "f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb",
            "size": 88291785,
        },
    },
}

DEFAULT_OUT_DIR = Path("CoreML")
DEFAULT_OUT_NAME = "DINOv2Small.mlpackage"
BACKBONE_CHOICES = ["dinov2_vits14", "dinov2_vits14_reg"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_digest(
    path: Path,
    expected_sha256: str,
    expected_size: int,
    label: str = "pinned DINOv2 artifact",
) -> str:
    digest = _sha256(path)
    actual_size = path.stat().st_size
    if digest != expected_sha256 or actual_size != expected_size:
        raise ValueError(
            f"{path}: does not match the {label} "
            f"(expected sha256={expected_sha256} size={expected_size}, "
            f"got sha256={digest} size={actual_size})"
        )
    return digest


def _download_verified(
    url: str,
    destination: Path,
    expected_sha256: str,
    expected_size: int,
    label: str,
) -> str:
    if destination.is_symlink():
        raise ValueError(f"Refusing to overwrite a symlink: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        candidate = Path(staging) / destination.name
        urlretrieve(url, candidate)
        digest = verified_digest(candidate, expected_sha256, expected_size, label=label)
        candidate.replace(destination)
    return digest


def _extract_verified_archive(archive_path: Path, extract_dir: Path) -> Path:
    extract_root = extract_dir.resolve()
    extract_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zf:
        for info in zf.infolist():
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Refusing to extract symlink entry from archive: {info.filename}")
            target = (extract_root / info.filename).resolve()
            if not target.is_relative_to(extract_root):
                raise ValueError(f"Refusing to extract path traversal entry: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    hubconf_matches = sorted(extract_root.glob("*/hubconf.py"))
    if len(hubconf_matches) != 1:
        raise ValueError(
            f"Expected exactly one hubconf.py in extracted DINOv2 archive, found {len(hubconf_matches)}"
        )
    return hubconf_matches[0].parent


def load_pinned_backbone(backbone_name: str):
    if backbone_name not in PINNED["weights"]:
        raise ValueError(f"Unsupported DINOv2 backbone: {backbone_name}")
    if not _HAS_TORCH:
        raise RuntimeError(
            "PyTorch is required to export DINOv2. Install dependencies with: "
            "pip install -r scripts/requirements.txt"
        )
    revision = PINNED["revision"]
    archive_info = PINNED["archive"]
    weight_info = PINNED["weights"][backbone_name]
    archive_url = PINNED["archive_url_template"].format(revision=revision)

    with tempfile.TemporaryDirectory(prefix="dinov2_pinned_") as staging:
        staging_path = Path(staging)
        archive_path = staging_path / f"dinov2-{revision}.zip"
        weight_path = staging_path / weight_info["filename"]

        archive_digest = _download_verified(
            archive_url,
            archive_path,
            archive_info["sha256"],
            archive_info["size"],
            label=f"pinned DINOv2 source archive ({revision})",
        )
        weight_digest = _download_verified(
            weight_info["url"],
            weight_path,
            weight_info["sha256"],
            weight_info["size"],
            label=f"pinned DINOv2 weights ({backbone_name})",
        )
        repo_dir = _extract_verified_archive(archive_path, staging_path / "src")
        backbone = torch.hub.load(
            str(repo_dir),
            backbone_name,
            source="local",
            pretrained=False,
        )
        state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state_dict, strict=True)
        backbone.eval()
    return backbone, archive_digest, weight_digest


class ANESafeViTAttention(nn.Module):
    """Drop-in replacement for DINOv2 Attention using explicit 4D (B, H, L, d) ops
    that compile cleanly to Apple Neural Engine FP16 without SDPA/3D-reshape bugs."""

    def __init__(self, orig_attn: nn.Module):
        super().__init__()
        self.num_heads = orig_attn.num_heads
        self.head_dim = orig_attn.qkv.in_features // orig_attn.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = orig_attn.qkv
        self.proj = orig_attn.proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q * self.scale, k.transpose(-2, -1))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class DINOv2SmallCoreML(nn.Module):
    def __init__(self, backbone: nn.Module, img_h: int, img_w: int):
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w
        self.patch_size = 14
        self.grid_h = img_h // self.patch_size
        self.grid_w = img_w // self.patch_size

        # Copy components from loaded DINOv2-Small (with optional register tokens)
        self.patch_embed_proj = backbone.patch_embed.proj
        self.cls_token = backbone.cls_token
        self.num_register_tokens = int(getattr(backbone, "num_register_tokens", 0))
        self.register_tokens = getattr(backbone, "register_tokens", None)
        self.blocks = backbone.blocks
        self.norm = backbone.norm

        # Replace every attention module with ANE-safe explicit 4D attention
        for blk in self.blocks:
            blk.attn = ANESafeViTAttention(blk.attn)

        # Precompute exact interpolated positional embeddings using backbone's own interpolation
        with torch.no_grad():
            dummy_tokens = torch.zeros(1, 1 + self.grid_h * self.grid_w, backbone.pos_embed.shape[-1])
            fixed_pos = backbone.interpolate_pos_encoding(dummy_tokens, self.img_w, self.img_h).detach().clone()
        self.register_buffer("fixed_pos_embed", fixed_pos)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("inv_std", (1.0 / torch.tensor([0.229, 0.224, 0.225])).view(1, 3, 1, 1))

    def forward(self, rgb: torch.Tensor):
        # rgb: [B, 3, H, W] in [0, 1]
        x = (rgb - self.mean) * self.inv_std
        x = self.patch_embed_proj(x)  # [B, D, gh, gw]
        b, d, gh, gw = x.shape
        x = x.reshape(b, d, gh * gw).transpose(1, 2)  # [B, N, D]
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.fixed_pos_embed
        if self.register_tokens is not None and self.num_register_tokens > 0:
            reg = self.register_tokens.expand(b, -1, -1)
            x = torch.cat([x[:, :1, :], reg, x[:, 1:, :]], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        cls_out = F.normalize(x[:, 0, :], dim=-1, eps=1e-6)
        patch_out = F.normalize(x[:, 1 + self.num_register_tokens :, :], dim=-1, eps=1e-6)
        return patch_out, cls_out


def export_dinov2(
    img_h: int = 224,
    img_w: int = 224,
    out_name: str = DEFAULT_OUT_NAME,
    backbone_name: str = "dinov2_vits14_reg",
    out_dir: Path | str = DEFAULT_OUT_DIR,
    skip_verify: bool = False,
) -> Path:
    if img_h <= 0 or img_w <= 0:
        raise ValueError(f"Height and width must be positive (got {img_h}x{img_w})")
    if img_h % 14 or img_w % 14:
        raise ValueError(f"Height and width must be multiples of 14 (got {img_h}x{img_w})")
    if not _HAS_TORCH:
        raise RuntimeError(
            "PyTorch is required to export DINOv2. Install dependencies with: "
            "pip install -r scripts/requirements.txt"
        )
    import coremltools as ct
    import numpy as np

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Loading pinned Meta DINOv2 backbone {backbone_name} "
        f"(Apache-2.0, {PINNED['repository']}@{PINNED['revision'][:12]})..."
    )
    backbone, archive_digest, weight_digest = load_pinned_backbone(backbone_name)

    # 1. Verify PyTorch wrapper vs stock backbone before CoreML export.
    # Compute stock reference outputs BEFORE wrapping mutates backbone.blocks.attn.
    sample = torch.rand(1, 3, img_h, img_w, dtype=torch.float32)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        ref = backbone.forward_features((sample - mean) / std)
        ref_patch = F.normalize(ref["x_norm_patchtokens"], dim=-1)
        ref_cls = F.normalize(ref["x_norm_clstoken"], dim=-1)

    wrapper = DINOv2SmallCoreML(backbone, img_h=img_h, img_w=img_w).eval()
    with torch.no_grad():
        w_patch, w_cls = wrapper(sample)
    print(
        f"Wrapper vs stock DINOv2 max_abs: patch={(w_patch - ref_patch).abs().max().item():.2e}, "
        f"cls={(w_cls - ref_cls).abs().max().item():.2e}"
    )

    traced = torch.jit.trace(wrapper, (sample,))
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
        inputs=[ct.TensorType(name="rgb", shape=(1, 3, img_h, img_w), dtype=np.float32)],
        outputs=[
            ct.TensorType(name="patch_tokens", dtype=np.float32),
            ct.TensorType(name="cls_token", dtype=np.float32),
        ],
    )
    mlmodel.author = "Meta DINOv2 (converted from facebookresearch/dinov2)"
    mlmodel.license = "Apache-2.0"
    mlmodel.short_description = (
        "DINOv2-Small Reg4 backbone with ImageNet normalization baked in; "
        "outputs L2-normalized patch_tokens and cls_token."
    )
    mlmodel.user_defined_metadata.update(
        {
            "source_repo": PINNED["repository"],
            "source_revision": PINNED["revision"],
            "source_archive_sha256": archive_digest,
            "source_sha256": weight_digest,
            "dinov2_backbone": backbone_name,
            "dinov2_checkpoint": PINNED["weights"][backbone_name]["filename"],
        }
    )
    out_path = out_dir / out_name
    if out_path.is_symlink():
        raise ValueError(f"Refusing to overwrite a package symlink: {out_path}")
    mlmodel.save(str(out_path))

    if skip_verify:
        print(f"Saved {out_path} (verification skipped)")
        return out_path

    # 2. Verify CoreML FP16 parity and latency on ANE (CPU_AND_NE) and ALL
    sample_np = sample.numpy()
    for cu_name, cu in [("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE), ("ALL", ct.ComputeUnit.ALL)]:
        loaded = ct.models.MLModel(str(out_path), compute_units=cu)
        # Warmup
        pred = loaded.predict({"rgb": sample_np})
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            pred = loaded.predict({"rgb": sample_np})
            times.append((time.perf_counter() - t0) * 1000.0)
        cm_patch = pred["patch_tokens"]
        cm_cls = pred["cls_token"]
        pt_patch = w_patch.numpy()
        pt_cls = w_cls.numpy()
        cos_patch = float(np.mean(np.sum(cm_patch * pt_patch, axis=-1)))
        cos_cls = float(np.sum(cm_cls * pt_cls))
        max_err = float(np.max(np.abs(cm_patch - pt_patch)))
        print(
            f"  CoreML [{cu_name}] {img_h}x{img_w}: median={np.median(times):.2f} ms, "
            f"patch_cos={cos_patch:.6f}, cls_cos={cos_cls:.6f}, max_abs={max_err:.5f}"
        )
    return out_path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination directory for the .mlpackage bundle (default: ./CoreML)",
    )
    parser.add_argument(
        "--out-name",
        default=DEFAULT_OUT_NAME,
        help=f"Output package name (default: {DEFAULT_OUT_NAME})",
    )
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--backbone", default="dinov2_vits14_reg", choices=BACKBONE_CHOICES)
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip post-export CoreML parity and latency verification",
    )
    args = parser.parse_args(argv)
    if args.height <= 0 or args.width <= 0:
        parser.error("--height and --width must be positive multiples of 14")
    if args.height % 14 or args.width % 14:
        parser.error("--height and --width must be multiples of 14")
    out = export_dinov2(
        args.height,
        args.width,
        args.out_name,
        args.backbone,
        out_dir=args.out_dir,
        skip_verify=args.skip_verify,
    )
    size_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Saved {out} ({size_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
