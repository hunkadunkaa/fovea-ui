#!/usr/bin/env python3
"""
Merge & Optimize Dual Saliency ONNX (Photo/UniSal + Mobile UI/MSI-Net UEyes)
============================================================================
Combines two ONNX saliency models into ONE single browser-ready `.onnx` file
with dynamic `alpha` blending:

    output(image, alpha) = alpha * norm(UI_Model(image))
                         + (1 - alpha) * norm(Photo_Model(image))

Designed to run in ~2 minutes on free Google Colab (or any Python 3.9+ machine):

    !pip install -q onnx onnxruntime onnxslim onnxconverter-common huggingface_hub requests
    !python merge_dual_saliency_onnx.py --quantize int8 --output dual_heatmap_ueyes_int8.onnx

Optional 1-click upload to your Hugging Face repo:

    !python merge_dual_saliency_onnx.py --quantize int8 --hf-repo YOUR_USER/figma-heatmap-models
"""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, compose, helper
import onnxruntime as ort

DEFAULT_PHOTO_URL = (
    "https://huggingface.co/mlboydaisuke/UniSal-Saliency-OpenVINO/resolve/main/unisal_fp16.onnx"
)
FOVEACAST_RELEASES_API = (
    "https://api.github.com/repos/khawkins98/foveacast-training/releases"
)


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[cache] Using existing {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "figma-heatmap-merger/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    print(f"[download] Done ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def discover_foveacast_onnx_url(duration_pref: str = "3s") -> str:
    """Query GitHub Releases of khawkins98/foveacast-training for MSI-Net UEyes ONNX."""
    print(f"[discover] Checking {FOVEACAST_RELEASES_API} ...")
    req = urllib.request.Request(
        FOVEACAST_RELEASES_API,
        headers={"User-Agent": "figma-heatmap-merger/1.0", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    candidates = []
    for rel in releases:
        for asset in rel.get("assets", []):
            name = asset.get("name", "")
            url = asset.get("browser_download_url", "")
            if name.endswith(".onnx") and url:
                score = 0
                low = name.lower()
                if duration_pref in low:
                    score += 10
                if "int8" in low or "q8" in low:
                    score += 5
                elif "fp16" in low:
                    score += 4
                if "v3" in low or "ueyes" in low or "msi" in low:
                    score += 3
                candidates.append((score, name, url))

    if not candidates:
        raise RuntimeError(
            "Could not auto-discover an .onnx asset in khawkins98/foveacast-training releases. "
            "Pass --ui-model path/to/your_ui_model.onnx or --ui-url <url> explicitly."
        )
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_name, best_url = candidates[0]
    print(f"[discover] Selected UI model asset: {best_name}")
    return best_url


def inspect_io(model: onnx.ModelProto):
    inp = model.graph.input[0]
    out = model.graph.output[0]
    in_dims = [d.dim_value if d.dim_value > 0 else None for d in inp.type.tensor_type.shape.dim]
    out_dims = [d.dim_value if d.dim_value > 0 else None for d in out.type.tensor_type.shape.dim]
    return {
        "in_name": inp.name,
        "in_dtype": inp.type.tensor_type.elem_type,
        "in_dims": in_dims,
        "out_name": out.name,
        "out_dtype": out.type.tensor_type.elem_type,
        "out_dims": out_dims,
    }


def make_branch_adapter(prefix: str, io_info: dict, shared_image_name: str, target_hw: tuple):
    """Create Cast + Resize adapter nodes feeding shared (1,3,256,256) FP32 image into a branch,
    and normalize + resize branch output to (1,1,256,256) FP32 in [0, 1]."""
    in_nodes = []
    out_nodes = []
    inits = []

    # 1. Input adapter: Resize if branch expects fixed spatial dims != target_hw, then Cast if needed
    cur_in = shared_image_name
    in_dims = io_info["in_dims"]
    exp_h = in_dims[2] if len(in_dims) == 4 and in_dims[2] else target_hw[0]
    exp_w = in_dims[3] if len(in_dims) == 4 and in_dims[3] else target_hw[1]

    if (exp_h, exp_w) != target_hw:
        roi_name = f"{prefix}in_roi"
        sizes_name = f"{prefix}in_sizes"
        inits.append(helper.make_tensor(roi_name, TensorProto.FLOAT, [0], []))
        inits.append(helper.make_tensor(sizes_name, TensorProto.INT64, [4], [1, 3, exp_h, exp_w]))
        resized_in = f"{prefix}resized_in"
        in_nodes.append(
            helper.make_node(
                "Resize",
                inputs=[cur_in, roi_name, "", sizes_name],
                outputs=[resized_in],
                mode="linear",
                coordinate_transformation_mode="half_pixel",
            )
        )
        cur_in = resized_in

    if io_info["in_dtype"] != TensorProto.FLOAT:
        cast_in = f"{prefix}cast_in"
        in_nodes.append(
            helper.make_node("Cast", inputs=[cur_in], outputs=[cast_in], to=io_info["in_dtype"])
        )
        cur_in = cast_in

    # Alias to exact prefixed branch input tensor
    in_nodes.append(helper.make_node("Identity", inputs=[cur_in], outputs=[io_info["in_name"]]))

    # 2. Output adapter: Cast to FP32 -> ensure 4D (1,1,H,W) -> Resize to target_hw -> Min-Max normalize [0,1]
    cur_out = io_info["out_name"]
    if io_info["out_dtype"] != TensorProto.FLOAT:
        cast_out = f"{prefix}cast_out"
        out_nodes.append(helper.make_node("Cast", inputs=[cur_out], outputs=[cast_out], to=TensorProto.FLOAT))
        cur_out = cast_out

    if len(io_info["out_dims"]) == 3:
        axes_name = f"{prefix}unsq_axes"
        inits.append(helper.make_tensor(axes_name, TensorProto.INT64, [1], [1]))
        unsq_out = f"{prefix}unsq_out"
        out_nodes.append(helper.make_node("Unsqueeze", inputs=[cur_out, axes_name], outputs=[unsq_out]))
        cur_out = unsq_out

    # Resize output to (1, 1, target_h, target_w)
    out_roi = f"{prefix}out_roi"
    out_sizes = f"{prefix}out_sizes"
    inits.append(helper.make_tensor(out_roi, TensorProto.FLOAT, [0], []))
    inits.append(helper.make_tensor(out_sizes, TensorProto.INT64, [4], [1, 1, target_hw[0], target_hw[1]]))
    resized_out = f"{prefix}resized_out"
    out_nodes.append(
        helper.make_node(
            "Resize",
            inputs=[cur_out, out_roi, "", out_sizes],
            outputs=[resized_out],
            mode="linear",
            coordinate_transformation_mode="half_pixel",
        )
    )

    # Min-Max normalize to [0, 1]: (x - min) / (max - min + eps)
    min_out = f"{prefix}min_val"
    max_out = f"{prefix}max_val"
    sub_out = f"{prefix}sub_min"
    span_out = f"{prefix}span"
    span_eps = f"{prefix}span_eps"
    norm_out = f"{prefix}norm_map"
    eps_name = f"{prefix}eps"
    inits.append(helper.make_tensor(eps_name, TensorProto.FLOAT, [1], [1e-6]))

    out_nodes.extend([
        helper.make_node("ReduceMin", inputs=[resized_out], outputs=[min_out], keepdims=1),
        helper.make_node("ReduceMax", inputs=[resized_out], outputs=[max_out], keepdims=1),
        helper.make_node("Sub", inputs=[resized_out, min_out], outputs=[sub_out]),
        helper.make_node("Sub", inputs=[max_out, min_out], outputs=[span_out]),
        helper.make_node("Add", inputs=[span_out, eps_name], outputs=[span_eps]),
        helper.make_node("Div", inputs=[sub_out, span_eps], outputs=[norm_out]),
    ])

    return in_nodes, out_nodes, inits, norm_out


def merge_models(photo_path: Path, ui_path: Path, out_path: Path, target_hw=(256, 256)):
    print(f"[merge] Loading Photo branch: {photo_path}")
    m_photo = onnx.load(str(photo_path))
    print(f"[merge] Loading UI branch:    {ui_path}")
    m_ui = onnx.load(str(ui_path))

    # Align opset to max(13, photo, ui)
    opset = max(
        13,
        max((op.version for op in m_photo.opset_import if op.domain in ("", "ai.onnx")), default=13),
        max((op.version for op in m_ui.opset_import if op.domain in ("", "ai.onnx")), default=13),
    )
    m_photo = onnx.version_converter.convert_version(m_photo, opset) if opset > 13 else m_photo
    m_ui = onnx.version_converter.convert_version(m_ui, opset) if opset > 13 else m_ui

    # Prefix every tensor & node in both graphs to guarantee zero name collisions
    m_photo = compose.add_prefix(m_photo, prefix="photo_")
    m_ui = compose.add_prefix(m_ui, prefix="ui_")

    photo_io = inspect_io(m_photo)
    ui_io = inspect_io(m_ui)
    print(f"[merge] Photo IO: {photo_io}")
    print(f"[merge] UI IO:    {ui_io}")

    shared_image = "image"
    alpha_name = "alpha"

    p_in, p_out, p_inits, p_norm = make_branch_adapter("adp_photo_", photo_io, shared_image, target_hw)
    u_in, u_out, u_inits, u_norm = make_branch_adapter("adp_ui_", ui_io, shared_image, target_hw)

    # Blend: out = alpha * u_norm + (1 - alpha) * p_norm
    one_name = "blend_one"
    blend_inits = [helper.make_tensor(one_name, TensorProto.FLOAT, [1], [1.0])]
    blend_nodes = [
        helper.make_node("Sub", inputs=[one_name, alpha_name], outputs=["one_minus_alpha"]),
        helper.make_node("Mul", inputs=[alpha_name, u_norm], outputs=["weighted_ui"]),
        helper.make_node("Mul", inputs=["one_minus_alpha", p_norm], outputs=["weighted_photo"]),
        helper.make_node("Add", inputs=["weighted_ui", "weighted_photo"], outputs=["saliency"]),
    ]

    # Combine nodes and initializers in strict topological order: input adapters -> branches -> output adapters -> blend
    all_nodes = (
        p_in
        + u_in
        + list(m_photo.graph.node)
        + list(m_ui.graph.node)
        + p_out
        + u_out
        + blend_nodes
    )
    all_inits = (
        list(m_photo.graph.initializer)
        + list(m_ui.graph.initializer)
        + p_inits
        + u_inits
        + blend_inits
    )

    graph = helper.make_graph(
        nodes=all_nodes,
        name="DualSaliencyEnsemble",
        inputs=[
            helper.make_tensor_value_info(shared_image, TensorProto.FLOAT, [1, 3, target_hw[0], target_hw[1]]),
            helper.make_tensor_value_info(alpha_name, TensorProto.FLOAT, [1]),
        ],
        outputs=[
            helper.make_tensor_value_info("saliency", TensorProto.FLOAT, [1, 1, target_hw[0], target_hw[1]]),
        ],
        initializer=all_inits,
    )

    merged = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    merged.ir_version = min(max(m_photo.ir_version, m_ui.ir_version), 9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(merged, str(out_path))
    print(f"[merge] Saved raw merged graph: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


def optimize_and_quantize(model_path: Path, quantize_mode: str) -> Path:
    cur_path = model_path

    # 1. Graph optimization (onnxslim: Conv-BN fusion + constant folding)
    try:
        import onnxslim

        print("[opt] Running onnxslim graph optimization...")
        slimmed = onnxslim.slim(str(cur_path))
        onnx.save(slimmed, str(cur_path))
        print(f"[opt] After onnxslim: {cur_path.stat().st_size / 1e6:.2f} MB")
    except ImportError:
        print("[opt] onnxslim not installed (skipping; install with `pip install onnxslim` for faster WASM).")
    except Exception as e:
        print(f"[opt] onnxslim skipped due to: {e}")

    # 2. Weight quantization (auto-skip if graph already contains QuantizeLinear/DequantizeLinear)
    if quantize_mode == "int8":
        m_check = onnx.load(str(cur_path))
        already_quant = any(
            n.op_type in ("DequantizeLinear", "QuantizeLinear", "QLinearConv")
            for n in m_check.graph.node
        )
        if already_quant:
            print("[quant] Graph already contains INT8 quantized nodes (skipping re-quantization).")
            return cur_path

        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = cur_path.with_name(cur_path.stem + "_int8.onnx")
        print(f"[quant] Running dynamic INT8 quantization -> {q_path}")
        quantize_dynamic(
            model_input=str(cur_path),
            model_output=str(q_path),
            weight_type=QuantType.QUInt8,
        )
        print(f"[quant] Final INT8 size: {q_path.stat().st_size / 1e6:.2f} MB")
        return q_path

    if quantize_mode == "fp16":
        from onnxconverter_common import float16

        fp16_path = cur_path.with_name(cur_path.stem + "_fp16.onnx")
        print(f"[quant] Converting weights to FP16 -> {fp16_path}")
        m = onnx.load(str(cur_path))
        m_fp16 = float16.convert_float_to_float16(m, keep_io_types=True)
        onnx.save(m_fp16, str(fp16_path))
        print(f"[quant] Final FP16 size: {fp16_path.stat().st_size / 1e6:.2f} MB")
        return fp16_path

    return cur_path


def verify_onnx(model_path: Path):
    print(f"[verify] Testing inference with onnxruntime on {model_path} ...")
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    dummy = np.random.randn(1, 3, 256, 256).astype(np.float32)

    for alpha_val in (0.0, 0.5, 1.0):
        t0 = time.perf_counter()
        out = sess.run(None, {"image": dummy, "alpha": np.array([alpha_val], dtype=np.float32)})[0]
        dt = (time.perf_counter() - t0) * 1000
        print(
            f"  alpha={alpha_val:.1f} -> shape={out.shape} "
            f"min={out.min():.4f} max={out.max():.4f} time={dt:.1f}ms"
        )
    print("[verify] PASSED! Ready for Figma plugin WASM.")


def upload_to_hf(model_path: Path, repo_id: str):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    remote_name = model_path.name
    print(f"[hf] Uploading {model_path} -> https://huggingface.co/{repo_id}/blob/main/{remote_name}")
    api.upload_file(
        path_or_fileobj=str(model_path),
        path_in_repo=remote_name,
        repo_id=repo_id,
        repo_type="model",
    )
    direct_url = f"https://huggingface.co/{repo_id}/resolve/main/{remote_name}?v=2.0"
    print("\n=== PASTE THIS INTO MODEL_CONFIG IN plugin/ui.html ===")
    print(f'  url: "{direct_url}",')
    print(f'  sourcePage: "https://huggingface.co/{repo_id}",')
    print(f'  sizeLabel: "~{round(model_path.stat().st_size / 1e6)} MB",')


def main():
    parser = argparse.ArgumentParser(description="Merge Photo (UniSal) + UI (MSI-Net UEyes) into 1 ONNX.")
    parser.add_argument("--photo-model", type=str, default=None, help="Local path to Photo ONNX (default: auto-download UniSal FP16)")
    parser.add_argument("--ui-model", type=str, default=None, help="Local path to UI ONNX (default: auto-download Foveacast MSI-Net UEyes)")
    parser.add_argument("--ui-url", type=str, default=None, help="Direct URL to UI ONNX")
    parser.add_argument("--duration", type=str, default="3s", choices=["1s", "3s", "7s"], help="Preferred Foveacast duration variant")
    parser.add_argument("--output", type=str, default="build/dual_heatmap_ueyes.onnx", help="Output merged ONNX path")
    parser.add_argument("--quantize", type=str, default="none", choices=["none", "fp16", "int8"], help="Quantization mode (default: none, since UniSal is FP16 & Foveacast is already INT8)")
    parser.add_argument("--hf-repo", type=str, default=None, help="Optional Hugging Face repo_id (e.g. username/figma-heatmap-models)")
    args = parser.parse_args()

    work_dir = Path("build/downloads")
    photo_path = Path(args.photo_model) if args.photo_model else download_file(DEFAULT_PHOTO_URL, work_dir / "unisal_fp16.onnx")

    if args.ui_model:
        ui_path = Path(args.ui_model)
    else:
        ui_url = args.ui_url or discover_foveacast_onnx_url(args.duration)
        ui_path = download_file(ui_url, work_dir / f"msinet_ueyes_{args.duration}.onnx")

    merged_path = merge_models(photo_path, ui_path, Path(args.output))
    final_path = optimize_and_quantize(merged_path, args.quantize)
    verify_onnx(final_path)

    if args.hf_repo:
        upload_to_hf(final_path, args.hf_repo)


if __name__ == "__main__":
    main()
