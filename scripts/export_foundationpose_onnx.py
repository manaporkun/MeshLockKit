"""Translate pinned NVIDIA FoundationPose ONNX graphs directly into Core ML.

This standalone exporter downloads the pinned public ONNX release from Hugging Face,
verifies its SHA-256 digests, and produces five Core ML packages when paired with
``export_dinov2_coreml.py``:

  * FoundationPoseRefine.mlpackage       (dynamic batch 1..64)
  * FoundationPoseRefine_B16.mlpackage   (fixed batch 16, ANE throughput)
  * FoundationPoseScoreFeature.mlpackage (dynamic batch 1..64)
  * FoundationPoseScoreCross.mlpackage   (dynamic pair count 1..512)

The FoundationPose weights are licensed by NVIDIA Corporation under the NVIDIA Open
Model License (NOML). See ``--write-notice`` for a redistribution NOTICE file.
"""
from __future__ import annotations

import argparse
import hashlib
from operator import add, mul, sub
from pathlib import Path
import tempfile
from urllib.request import urlretrieve

PINNED = {
    "repository": "nvidia/foundationpose",
    "revision": "18d8309afc9790cddc03a1d50bc69954dc058693",
    "url_template": "https://huggingface.co/nvidia/foundationpose/resolve/{revision}/{filename}",
    "files": {
        "refiner_net.onnx": {
            "sha256": "4a4445d2506b1bfc0a8d62fa80f8780a7e37bb0df13bb09aa5dd04a03bf0c954",
            "size": 68158609,
        },
        "score_net.onnx": {
            "sha256": "bb7208919557560ecb0e10a30612821f0025a2578190b17677bdf3653514a48d",
            "size": 63910103,
        },
    },
}

NOTICE = "Licensed by NVIDIA Corporation under the NVIDIA Open Model License"
NOTICE_FILENAME = "NOTICE.txt"
NOML_URL = (
    "https://www.nvidia.com/en-us/agreements/enterprise-software/"
    "nvidia-open-model-license/"
)
DEFAULT_ONNX_DIR = Path("onnx-cache")
DEFAULT_OUT_DIR = Path("CoreML")

# The pinned scorer averages spatial tokens into one 512-vector per pair.
# The following reshape batches those vectors for cross-candidate attention.
FEATURE = "/ReduceMean_output_0"
CROSS_INPUT = "/Reshape_2_output_0"
CROSS_OUTPUT = "/linear/Add_output_0"

ONLY_CHOICES = ("all", "refine", "score-feature", "score-cross")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_digest(path: Path) -> str:
    digest = _sha256(path)
    expected = PINNED["files"][path.name]
    if digest != expected["sha256"] or path.stat().st_size != expected["size"]:
        raise ValueError(f"{path}: does not match the pinned ONNX release")
    return digest


def print_notice() -> None:
    print(f"{NOTICE} (NOML section 3.1).")
    print(
        "Redistributed apps must bundle a copy of the NVIDIA Open Model License "
        f"and a Notice file stating: {NOTICE}"
    )


def write_notice(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / NOTICE_FILENAME
    path.write_text(
        f"{NOTICE}\n\n"
        "The FoundationPose Core ML packages in this directory are converted from the\n"
        "pinned nvidia/foundationpose ONNX release\n"
        f"(revision {PINNED['revision']}).\n\n"
        "They are governed by the NVIDIA Open Model License (NOML):\n"
        f"{NOML_URL}\n\n"
        "NOML section 3.1 requires redistributed applications to bundle a copy of the\n"
        "license agreement and this notice.\n"
    )
    return path


def verify_sources(directory: Path) -> bool:
    """Check every pinned ONNX file in ``directory`` without downloading anything."""
    ok = True
    for filename, expected in PINNED["files"].items():
        path = directory / filename
        if not path.is_file():
            print(f"[missing] {filename}: expected at {path}")
            ok = False
            continue
        try:
            digest = verified_digest(path)
        except ValueError as exc:
            print(f"[mismatch] {exc}")
            ok = False
        else:
            print(f"[ok] {filename}: sha256={digest} size={expected['size']}")
    return ok


def load_source(directory: Path, filename: str, download: bool = False):
    import onnx

    path = directory / filename
    if download:
        needs_download = True
        if path.is_file():
            try:
                verified_digest(path)
            except ValueError:
                needs_download = True
            else:
                needs_download = False
        if needs_download:
            print(NOTICE)
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory) as staging:
                candidate = Path(staging) / filename
                urlretrieve(
                    PINNED["url_template"].format(
                        revision=PINNED["revision"], filename=filename
                    ),
                    candidate,
                )
                verified_digest(candidate)
                candidate.replace(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; pass --download to fetch the pinned ONNX release"
        )
    digest = verified_digest(path)
    model = onnx.load(path, load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError("External ONNX weights are unsupported")
    return model, digest


def translate(graph, inputs, outputs):
    """Lower only the nodes reachable between the selected graph boundaries."""
    import numpy as np
    import sympy
    from coremltools.converters.mil.mil import Builder as mb, types
    from onnx import helper, numpy_helper

    producers = {name: node for node in graph.node for name in node.output}

    def array(tensor):
        value = numpy_helper.to_array(tensor)
        return np.asarray(np.clip(value, -(2**31), 2**31 - 1), dtype=np.int32) if value.dtype == np.int64 else value

    initializers = {t.name: array(t) for t in graph.initializer}
    values = {**initializers, **inputs}

    def constant(value):
        return value if isinstance(value, np.ndarray) else value.val

    splits = {}
    # MIL may assign fresh symbols to concat and reshape results. Keep the
    # ONNX dimension relationships so Shape/Gather can be evaluated at export time.
    shapes = {}

    def shape_of(value):
        return shapes.get(id(value), tuple(value.shape))

    def attributes(node):
        return {a.name: helper.get_attribute_value(a) for a in node.attribute}

    def layer_norm(node):
        """Recognize the affine normalization emitted by the ONNX exporter."""
        def source(name, op):
            candidate = producers.get(name)
            return candidate.input if candidate is not None and candidate.op_type == op else ()

        for affine, bias in (node.input, node.input[::-1]):
            scale = source(affine, "Mul")
            if not scale:
                continue
            for division, gain in (scale, scale[::-1]):
                div = source(division, "Div")
                if not div:
                    continue
                centered, denominator = div
                difference = source(centered, "Sub")
                root = source(denominator, "Sqrt")
                if not difference or not root:
                    continue
                x, mean = difference
                variance = source(root[0], "Add")
                if tuple(source(mean, "ReduceMean")) != (x,) or not variance:
                    continue
                avg, epsilon = variance
                avg_input = source(avg, "ReduceMean")
                power = source(avg_input[0], "Pow") if avg_input else ()
                if not power or power[0] != centered:
                    continue
                params = [constant(resolve(name)) for name in (gain, bias, epsilon, power[1])]
                gamma, beta, eps, exponent = params
                if any(value is None for value in params) or np.shape(eps) != () or np.shape(exponent) != ():
                    continue
                reductions = [attributes(producers[name]) for name in (mean, avg)]
                axes = [attrs.get("axes") for attrs in reductions]
                if exponent != 2 or axes[0] != axes[1] or axes[0] is None:
                    continue
                if any(attrs.get("keepdims", 1) == 0 for attrs in reductions):
                    continue
                return mb.layer_norm(x=resolve(x), axes=axes[0], gamma=gamma, beta=beta, epsilon=eps)
        return None

    def independent_batch_branches(name, count):
        """Push a batch split through a shared pointwise/spatial CNN."""
        node = producers.get(name)
        if node is None:
            return None
        attrs = attributes(node)
        if node.op_type == "Concat" and attrs["axis"] == 0 and len(node.input) == count:
            branches = [resolve(key) for key in node.input]
            if all(shape_of(branch) == shape_of(branches[0]) for branch in branches):
                return branches
            return None
        if node.op_type not in {"Conv", "Relu", "Add"}:
            return None
        if node.op_type == "Conv" and any(key not in initializers for key in node.input[1:]):
            return None

        # Residual additions may consume two paths through the same shared encoder.
        input_count = 2 if node.op_type == "Add" else 1
        paths = [batch_branches(key, count) for key in node.input[:input_count]]
        if any(path is None for path in paths):
            return None
        params = [resolve(key) for key in node.input[input_count:]]
        return [lower(node, [*parts, *params], attrs) for parts in zip(*paths)]

    branch_cache = {}

    def batch_branches(name, count):
        key = (name, count)
        if key not in branch_cache:
            branch_cache[key] = independent_batch_branches(name, count)
        return branch_cache[key]

    def reshape_static(x, dims):
        target = [int(d) if not isinstance(d, sympy.Expr) or d.is_number else -1 for d in dims]
        if target.count(-1) > 1:
            raise ValueError(f"Cannot lower reshape with target {dims}")
        result = mb.reshape(x=x, shape=target)
        shapes[id(result)] = tuple(dims)
        return result

    def operation(tensor, kind):
        op = getattr(tensor, "op", None)
        return op if op is not None and op.op_type == kind else None

    def batch_major_attention(tensor, permutation):
        """Recognize packed sequence-major self-attention and lower in batch order."""
        def transpose_of(value, perm):
            op = operation(value, "transpose")
            return op if op is not None and list(op.perm.val) == perm else None

        def unpack(value, perm):
            op = transpose_of(value, perm)
            return operation(op.x, "reshape") if op is not None else None

        if permutation != [1, 0, 2]:
            return None
        restored = operation(tensor, "reshape")
        output_linear = operation(restored.x, "linear") if restored is not None else None
        flattened = operation(output_linear.x, "reshape") if output_linear is not None else None
        context = transpose_of(flattened.x, [1, 0, 2]) if flattened is not None else None
        product = operation(context.x, "matmul") if context is not None else None
        softmax = operation(product.x, "softmax") if product is not None else None
        logits = operation(softmax.x, "matmul") if softmax is not None else None
        if logits is None or softmax.axis.val != -1:
            return None
        if any(op.transpose_x.val or op.transpose_y.val for op in (product, logits)):
            return None
        scaling = operation(logits.x, "real_div")
        if scaling is None or scaling.y.val is None or np.shape(scaling.y.val) != ():
            return None
        q = unpack(scaling.x, [1, 0, 2])
        k = unpack(logits.y, [1, 2, 0])
        v = unpack(product.y, [1, 0, 2])
        if any(part is None for part in (q, k, v)):
            return None
        split = operation(q.x, "split")
        if split is None or list(split.outputs) != [q.x, k.x, v.x] or split.axis.val not in (-1, 2):
            return None
        projection = operation(split.x, "linear")
        sequence_major = transpose_of(projection.x, [1, 0, 2]) if projection is not None else None
        if sequence_major is None:
            return None

        sequence, batch, channels = shape_of(q.x)
        head_dim = shape_of(q.outputs[0])[-1]
        if not isinstance(head_dim, (int, np.integer, sympy.Integer)) or channels % head_dim:
            return None
        heads = int(channels / head_dim)
        if any(shape_of(part.x) != (sequence, batch, channels)
               or shape_of(part.outputs[0]) != (sequence, batch * heads, head_dim)
               for part in (q, k, v)):
            return None
        output_channels = output_linear.weight.shape[0]
        if (shape_of(flattened.outputs[0]) != (sequence * batch, channels)
                or shape_of(tensor) != (sequence, batch, output_channels)):
            return None

        packed = mb.linear(x=sequence_major.x, weight=projection.weight, bias=projection.bias)
        q, k, v = [
            reshape_static(part, (batch, sequence, heads, head_dim))
            for part in mb.split(x=packed, axis=-1, split_sizes=[int(channels)] * 3)
        ]
        q = mb.mul(x=q, y=np.float32(1 / scaling.y.val))
        query = mb.transpose(x=q, perm=[0, 2, 1, 3])
        key = mb.transpose(x=k, perm=[0, 2, 3, 1])
        values = mb.transpose(x=v, perm=[0, 2, 1, 3])
        logits = mb.matmul(x=query, y=key)
        result = mb.matmul(x=mb.softmax(x=logits, axis=-1), y=values)
        result = mb.transpose(x=result, perm=[0, 2, 1, 3])
        result = reshape_static(result, (batch, sequence, channels))
        return mb.linear(x=result, weight=output_linear.weight, bias=output_linear.bias)

    def affine_projection(node):
        for product, bias in (node.input, node.input[::-1]):
            matmul = producers.get(product)
            if matmul is None or matmul.op_type != "MatMul":
                continue
            x, weight = matmul.input
            weight, bias = initializers.get(weight), initializers.get(bias)
            if weight is not None and bias is not None and weight.ndim == 2 and bias.shape == (weight.shape[1],):
                x = resolve(x)
                result = mb.linear(x=x, weight=weight.T, bias=bias)
                shapes[id(result)] = (*shape_of(x)[:-1], weight.shape[1])
                return result
        return None

    def lower(node, args, attr):
        op = node.op_type
        x = args[0] if args else None
        if op == "Constant":
            return array(attr["value"])
        if op == "Conv":
            padding = attr.get("pads", [0, 0, 0, 0])
            return mb.conv(x=x, weight=args[1], bias=args[2] if len(args) == 3 else None,
                           strides=attr.get("strides", [1, 1]),
                           dilations=attr.get("dilations", [1, 1]), groups=attr.get("group", 1),
                           pad_type="custom" if any(padding) else "valid",
                           pad=[padding[0], padding[2], padding[1], padding[3]] if any(padding) else None)
        if op == "Shape":
            return np.array(shape_of(x), dtype=object)
        if op == "Gather":
            if isinstance(x, np.ndarray):
                return np.asarray(np.take(x, constant(args[1]), axis=attr.get("axis", 0)))
            return mb.gather(x=x, indices=args[1], axis=attr.get("axis", 0))
        if op == "Unsqueeze":
            if isinstance(x, np.ndarray):
                return np.expand_dims(x, tuple(constant(args[1])))
            return mb.expand_dims(x=x, axes=constant(args[1]))
        if op == "Concat":
            if all(isinstance(arg, np.ndarray) for arg in args):
                return np.concatenate(args, axis=attr["axis"])
            axis = attr["axis"]
            result = mb.concat(values=args, axis=axis)
            dims = list(shape_of(x))
            dims[axis] = sum(shape_of(arg)[axis] for arg in args)
            shapes[id(result)] = tuple(dims)
            return result
        if op == "Reshape":
            target = constant(args[1])
            if target is not None:
                symbolic_target = list(target)
                if -1 in symbolic_target:
                    index = symbolic_target.index(-1)
                    symbolic_target[index] = sympy.prod(shape_of(x)) / sympy.prod(
                        d for i, d in enumerate(symbolic_target) if i != index)
                return reshape_static(x, symbolic_target)
            raise ValueError(f"Cannot lower reshape {node.output[0]} with target {target}")
        if op == "Transpose":
            result = batch_major_attention(x, attr["perm"])
            if result is None:
                result = mb.transpose(x=x, perm=attr["perm"])
            shapes[id(result)] = tuple(shape_of(x)[i] for i in attr["perm"])
            return result
        if op == "Slice":
            starts, ends, axes, *steps = args[1:]
            axes = constant(axes)
            rank = len(shape_of(x))
            starts, ends = constant(starts), constant(ends)
            step = constant(steps[0]) if steps else np.ones(len(axes), dtype=np.int32)
            if len(axes) == 1 and step[0] == 1:
                axis = int(axes[0]) % rank
                length = shape_of(x)[axis]
                start, end = starts[0], ends[0]
                end = length if end == 2**31 - 1 else end
                for count in (2, 3):
                    width = sympy.sympify(length) / count
                    for part in range(count):
                        if start == part * width and end == (part + 1) * width:
                            key = (node.input[0], axis, count)
                            if key not in splits:
                                pieces = batch_branches(node.input[0], count) if axis == 0 else None
                                if pieces is None and not width.is_Integer:
                                    raise ValueError(f"Cannot statically partition {node.input[0]} on axis {axis}")
                                splits[key] = pieces or mb.split(x=x, axis=axis, num_splits=count)
                                dims = list(shape_of(x))
                                dims[axis] = width
                                for piece in splits[key]:
                                    shapes[id(piece)] = tuple(dims)
                            return splits[key][part]
            begin, end, stride, end_mask = [0]*rank, [0]*rank, [1]*rank, [True]*rank
            for index, axis in enumerate(axes):
                begin[axis], end[axis], stride[axis] = int(starts[index]), int(ends[index]), int(step[index])
                end_mask[axis] = end[axis] == 2**31 - 1
            return mb.slice_by_index(x=x, begin=begin, end=end, stride=stride, end_mask=end_mask)
        if op == "Cast":
            if isinstance(x, np.ndarray) and attr["to"] == 7:
                return x
            return mb.cast(x=x, dtype={1: "fp32", 7: "int32"}[attr["to"]])
        if op == "ReduceMean":
            return mb.reduce_mean(x=x, axes=attr.get("axes"), keep_dims=bool(attr.get("keepdims", 1)))
        if op == "Softmax":
            return mb.softmax(x=x, axis=attr.get("axis", -1))
        if op == "MatMul":
            return mb.matmul(x=x, y=args[1])
        if op == "Gemm":
            if attr.get("transA", 0) or attr.get("alpha", 1) != 1 or attr.get("beta", 1) != 1:
                raise ValueError(f"Unsupported Gemm attributes {attr}")
            weight = constant(args[1])
            return mb.linear(x=x, weight=weight if attr.get("transB", 0) else weight.T, bias=args[2])
        if op in {"Relu", "Sqrt", "Identity"}:
            return getattr(mb, op.lower())(x=x)
        if op in {"Add", "Sub", "Mul", "Div", "Pow"}:
            y = args[1]
            if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
                if op in {"Add", "Sub", "Mul"}:
                    return np.asarray({"Add": add, "Sub": sub, "Mul": mul}[op](x, y))
                if op == "Div" and (x.dtype.kind in "iuO" and y.dtype.kind in "iuO"):
                    return np.asarray(x // y)
            operation = {"Div": "real_div"}.get(op, op.lower())
            if op == "Div" and getattr(x, "dtype", None) == types.int32:
                operation = "floor_div"
            return getattr(mb, operation)(x=x, y=args[1])
        raise ValueError(f"Unsupported ONNX operator {op}")

    def resolve(name):
        if name not in values:
            node = producers[name]
            fused = None
            if node.op_type == "Add":
                fused = affine_projection(node)
                if fused is None:
                    fused = layer_norm(node)
            if fused is not None:
                values[name] = fused
                return fused
            args = [resolve(key) for key in node.input]
            result = lower(node, args, attributes(node))
            if node.op_type in {"Conv", "Relu"}:
                shapes[id(result)] = (*shape_of(args[0])[:1], *result.shape[1:])
            if node.op_type in {"MatMul", "Gemm", "Add"} and not isinstance(result, np.ndarray):
                # ONNX broadcasting preserves the leading dimensions of the tensor.
                tensor = max(args, key=lambda value: len(shape_of(value)))
                if node.op_type != "MatMul" or len(shape_of(args[1])) == 2:
                    shapes[id(result)] = (*shape_of(tensor)[:-1], result.shape[-1])
            values[name] = result
        return values[name]

    return [resolve(name) for name in outputs]


def export(model, digest, directory, kind, fixed=False):
    import coremltools as ct
    import numpy as np
    from coremltools.converters.mil.mil import Builder as mb, Function, Program, types

    cross = kind == "ScoreCross"
    refine = kind == "Refine"
    suffix = "_B16" if fixed else ""
    if cross:
        dims = (1, ct.RangeDim(1, 512, default=252), 512)
        native_inputs, public_inputs = [CROSS_INPUT], ["feats"]
        native_outputs, public_outputs = [CROSS_OUTPUT], ["score_logit"]
    else:
        dims = (16 if fixed else ct.RangeDim(1, 64, default=1 if refine else 16), 6, 160, 160)
        native_inputs, public_inputs = ["inputA", "inputB"], ["render_input", "obs_input"]
        native_outputs = ["trans", "rot"] if refine else [FEATURE]
        public_outputs = native_outputs if refine else ["feat"]

    shape = tuple(d.symbol if isinstance(d, ct.RangeDim) else d for d in dims)
    placeholders = {name: mb.placeholder(shape=shape, dtype=types.fp32) for name in public_inputs}
    with Function(placeholders, opset_version=ct.target.iOS17) as function:
        results = translate(model.graph, dict(zip(native_inputs, function.inputs.values())), native_outputs)
        if cross:
            outputs = [mb.squeeze(x=results[0], axes=[-1], name="score_logit")]
        else:
            outputs = [mb.identity(x=value, name=name) for name, value in zip(public_outputs, results)]
        function.set_outputs(outputs)
    program = Program()
    program.add_function("main", function)
    converted = ct.convert(
        program, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
        inputs=[ct.TensorType(name=name, shape=dims, dtype=np.float32) for name in public_inputs],
        outputs=[ct.TensorType(name=name, dtype=np.float32) for name in public_outputs],
        compute_precision=ct.precision.FLOAT16, skip_model_load=True,
    )
    converted.author = "NVIDIA Corporation (converted from nvidia/foundationpose ONNX release)"
    converted.license = "NVIDIA Open Model License (NOML)"
    metadata = dict(source_repo=PINNED["repository"], source_revision=PINNED["revision"],
                    source_sha256=digest, license_notice=NOTICE,
                    foundationpose_checkpoint="refiner_net.onnx" if refine else "score_net.onnx")
    if cross:
        metadata.update(max_pairs="512", default_pairs="252")
    else:
        metadata.update(c_in="6", input_resize="160x160", crop_ratio="1.2" if refine else "1.1",
                        normalize_xyz="True", z_invalid="0.001" if refine else "0.1",
                        batch_mode="fixed:16" if fixed else "flex:1..64")
        if refine:
            metadata.update(trans_rep="tracknet", rot_rep="axis_angle",
                            rot_normalizer="0.3490658503988659")
    converted.user_defined_metadata.update(metadata)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"FoundationPose{kind}{suffix}.mlpackage"
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite a package symlink: {path}")
    converted.save(str(path))
    return path


def build_plan(only: str, skip_b16: bool):
    """Return ordered (source filename, kind, fixed) export steps for ``--only``."""
    steps = []
    if only in ("all", "refine"):
        steps.append(("refiner_net.onnx", "Refine", False))
        if not skip_b16:
            steps.append(("refiner_net.onnx", "Refine", True))
    if only in ("all", "score-feature"):
        steps.append(("score_net.onnx", "ScoreFeature", False))
    if only in ("all", "score-cross"):
        steps.append(("score_net.onnx", "ScoreCross", False))
    return steps


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=DEFAULT_ONNX_DIR,
        help="Directory containing (or receiving) pinned ONNX files (default: ./onnx-cache)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination directory for .mlpackage bundles (default: ./CoreML)",
    )
    parser.add_argument("--download", action="store_true", help="Download missing pinned ONNX files")
    parser.add_argument(
        "--only",
        choices=ONLY_CHOICES,
        default="all",
        help="Export only one FoundationPose graph group (default: all)",
    )
    parser.add_argument("--skip-b16", action="store_true", help="Skip the fixed batch-16 Refine package")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify pinned ONNX SHA-256 digests and sizes, then exit without exporting",
    )
    parser.add_argument(
        "--write-notice",
        action="store_true",
        help=f"Write {NOTICE_FILENAME} with the NOML section 3.1 notice into --out-dir",
    )
    args = parser.parse_args(argv)

    if args.verify:
        return 0 if verify_sources(args.onnx_dir) else 1

    destination = args.out_dir.resolve()
    print_notice()
    if args.write_notice:
        notice_path = write_notice(destination)
        print(f"Wrote {notice_path}")
    else:
        print(
            f"Pass --write-notice to write {NOTICE_FILENAME} into {destination} for redistribution."
        )

    steps = build_plan(args.only, args.skip_b16)
    loaded = {}
    for filename, kind, fixed in steps:
        if filename not in loaded:
            loaded[filename] = load_source(args.onnx_dir, filename, args.download)
        model, digest = loaded[filename]
        path = export(model, digest, destination, kind, fixed=fixed)
        print(f"Exported {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
