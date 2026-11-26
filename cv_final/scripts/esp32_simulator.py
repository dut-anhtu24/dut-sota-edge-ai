"""
ESP32-S3 TFLite Micro Performance, Latency & PSRAM Arena Simulator.
Calibrated directly against:
  1) BTC measured baseline on real ESP32-S3 @ 240 MHz: 1389 ms, ~1500 KB Arena
  2) Exact esp-nn v1.5.0 scratch & dispatch rules from esp_nn_conv_dispatch_esp32s3.h
"""
import re
from pathlib import Path
import numpy as np
import tensorflow as tf


OP_TO_RESOLVER = {
    "CONV_2D": "AddConv2D()",
    "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D()",
    "MAX_POOL_2D": "AddMaxPool2D()",
    "AVERAGE_POOL_2D": "AddAveragePool2D()",
    "ADD": "AddAdd()",
    "MUL": "AddMul()",
    "CONCATENATION": "AddConcatenation()",
    "RESIZE_NEAREST_NEIGHBOR": "AddResizeNearestNeighbor()",
    "RESIZE_BILINEAR": "AddResizeBilinear()",
    "TRANSPOSE_CONV": "AddTransposeConv()",
    "RESHAPE": "AddReshape()",
    "PAD": "AddPad()",
    "RELU": "AddRelu()",
    "RELU6": "AddRelu6()",
    "LOGISTIC": "AddLogistic()",
    "SOFTMAX": "AddSoftmax()",
    "MEAN": "AddMean()",
    "QUANTIZE": "AddQuantize()",
    "DEQUANTIZE": "AddDequantize()",
}


def exact_esp_nn_dw_scratch(ih, iw, oh, ow, kh, kw, ch, ch_mult=1):
    # Mirrors esp_nn_depthwise_conv_scratch_size_esp32s3_impl in esp_nn_conv_dispatch_esp32s3.h
    f_sz = kh * kw * ch * ch_mult
    if ch_mult == 1 and (ch % 8 == 0):
        if kh == 3 and kw == 3:
            if ch % 16 == 0:
                return min(40 * 1024 + 64, f_sz + (ih + 2) * (iw + 2) * ch + 32)
            elif ch >= 12:
                new_ch = (ch + 15) & ~15
                return 9 * new_ch + (iw + 2) * (ih + 2) * new_ch + ow * oh * new_ch + 12 * new_ch + 64
            else:
                return 2 * (f_sz + iw * ih * ch) + 32
        total_s16 = 2 * (f_sz + iw * ih * ch)
        return total_s16 + 32 if total_s16 <= 48 * 1024 else 2 * f_sz + 2 * iw * kh * ch + 32
    elif ch_mult == 1 and ch > 3:
        pad_ch = (ch + 7) & ~7
        return 2 * f_sz + 2 * iw * ih * pad_ch + ow * oh * pad_ch + 12 * pad_ch + 64
    return 256


def simulate_tflite_esp32s3(tflite_bytes_or_path, include_intent_ms=2.0, verbose=True):
    if isinstance(tflite_bytes_or_path, (str, Path)):
        tflite_bytes = Path(tflite_bytes_or_path).read_bytes()
    else:
        tflite_bytes = tflite_bytes_or_path

    interp = tf.lite.Interpreter(
        model_content=tflite_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()

    t_details = {t["index"]: t for t in interp.get_tensor_details()}
    ops = interp._get_ops_details()

    op_outputs = {tid for op in ops for tid in op["outputs"] if tid >= 0}
    graph_inputs = {d["index"] for d in interp.get_input_details()}
    activation_ids = op_outputs | graph_inputs

    tensor_birth = {d["index"]: 0 for d in interp.get_input_details()}
    tensor_death = {}

    for step, op in enumerate(ops):
        for tid in op["inputs"]:
            if tid in activation_ids:
                tensor_death[tid] = step
        for tid in op["outputs"]:
            if tid in activation_ids:
                if tid not in tensor_birth:
                    tensor_birth[tid] = step
                tensor_death[tid] = max(tensor_death.get(tid, step), step)

    total_macs = 0
    total_params = 0
    total_cycles_m = 0.0
    max_scratch_bytes = 0
    unique_ops = []
    unsupported_ops = []
    layer_logs = []

    SCALE_CALIB = 1.54  # Matched so BTC baseline det_model.cc predicts ~1380 ms (real=1389 ms)

    for step, op in enumerate(ops):
        op_name = op["op_name"]
        if op_name not in unique_ops:
            unique_ops.append(op_name)
        if op_name not in OP_TO_RESOLVER:
            unsupported_ops.append(op_name)

        ins = [t_details[i] for i in op["inputs"] if i >= 0]
        outs = [t_details[i] for i in op["outputs"] if i >= 0]
        in_shape = tuple(int(v) for v in ins[0]["shape"])
        out_shape = tuple(int(v) for v in outs[0]["shape"])

        macs = 0
        params = 0
        scratch = 0
        eff_m_cycles = 0.0
        note = ""

        if op_name == "CONV_2D" and len(ins) >= 2:
            w_shape = tuple(int(v) for v in ins[1]["shape"])  # [out_c, kh, kw, in_c]
            out_c, kh, kw, in_c = w_shape
            oh, ow = out_shape[1], out_shape[2]
            ih, iw = in_shape[1], in_shape[2]
            macs = oh * ow * kh * kw * in_c * out_c
            params = out_c * kh * kw * in_c + (out_c if len(ins) > 2 else 0)

            is_1x1 = (kh == 1 and kw == 1 and ih == oh and iw == ow)
            is_3x3_fast = (kh == 3 and kw == 3 and in_c >= 16 and (in_c % 16) == 0 and out_c >= 16)

            if is_1x1 and (in_c % 8 == 0) and (out_c % 8 == 0):
                eff_m_cycles = (macs / 1e6) / 4.2
                panel_sz = 24 * in_c + 16 * 1024 + 64 if (in_c * out_c > 24 * 1024) else 0
                scratch = max(2 * 8 * ((in_c + 7) & ~7) + 64, 16 * in_c + 8 * in_c + 8 * out_c + 64, panel_sz)
                note = "SIMD 1x1 mult8"
            elif is_3x3_fast:
                eff_m_cycles = (macs / 1e6) / 3.1
                wlen = (9 * in_c + 15) & ~15
                scratch = 16 * wlen + 8 * wlen + 16 * 1024 + 64
                note = "SIMD 3x3 batched"
            elif in_c == 3:
                eff_m_cycles = (macs / 1e6) / 0.65
                wlen = 9 * 3
                scratch = out_c * 4 + out_c * 32 + 256 if (kh * kw * in_c >= 16) else (ih + 2) * (iw + 2) * 3 + out_c * 32
                note = "Stem (in_c=3)"
            else:
                eff_m_cycles = (macs / 1e6) / 1.4
                scratch = out_c * kh * kw * ((in_c + 15) & ~15) + out_c * 4 + 2048
                note = "General padded"

            io_bytes = int(np.prod(in_shape) + np.prod(out_shape))
            eff_m_cycles += (io_bytes / 1e6) * 18.0

        elif op_name == "DEPTHWISE_CONV_2D" and len(ins) >= 2:
            w_shape = tuple(int(v) for v in ins[1]["shape"])  # [1, kh, kw, out_c]
            _, kh, kw, out_c = w_shape
            oh, ow = out_shape[1], out_shape[2]
            ih, iw = in_shape[1], in_shape[2]
            in_c = in_shape[3]
            ch_mult = max(1, out_c // max(1, in_c))
            macs = oh * ow * kh * kw * out_c
            params = kh * kw * out_c + (out_c if len(ins) > 2 else 0)
            scratch = exact_esp_nn_dw_scratch(ih, iw, oh, ow, kh, kw, in_c, ch_mult)

            if kh == 3 and kw == 3 and ch_mult == 1 and (in_c % 16 == 0):
                eff_m_cycles = (macs / 1e6) / 2.4
                note = "SIMD DW 3x3 (%16)"
            elif kh == 3 and kw == 3 and ch_mult == 1 and (in_c % 8 == 0):
                eff_m_cycles = (macs / 1e6) / 1.5
                note = "DW %8 (ch pad)"
            else:
                eff_m_cycles = (macs / 1e6) / 0.7
                note = "DW unaligned"
            io_bytes = int(np.prod(in_shape) + np.prod(out_shape))
            eff_m_cycles += (io_bytes / 1e6) * 20.0

        elif op_name in ("MAX_POOL_2D", "AVERAGE_POOL_2D", "ADD", "MUL", "CONCATENATION", "RESIZE_NEAREST_NEIGHBOR", "RESIZE_BILINEAR"):
            elems = int(np.prod(out_shape))
            io_bytes = sum(int(np.prod(t["shape"])) for t in ins if len(t["shape"]) == 4) + elems
            eff_m_cycles = (io_bytes / 1e6) * 22.0 + 0.05
            scratch = 256
            note = "Memory/elementwise"

        elif op_name == "TRANSPOSE_CONV" and len(ins) >= 2:
            w_shape = tuple(int(v) for v in ins[1]["shape"])
            out_c, kh, kw, in_c = w_shape
            ih, iw = in_shape[1], in_shape[2]
            macs = ih * iw * kh * kw * in_c * out_c
            params = out_c * kh * kw * in_c
            eff_m_cycles = (macs / 1e6) / 1.5
            scratch = int(np.prod(out_shape)) * 2 + 1024
        else:
            elems = int(np.prod(out_shape))
            eff_m_cycles = (elems / 1e6) * 25.0 + 0.05

        eff_m_cycles *= SCALE_CALIB
        total_macs += macs
        total_params += params
        total_cycles_m += eff_m_cycles
        max_scratch_bytes = max(max_scratch_bytes, scratch)
        layer_logs.append((step, op_name, in_shape, out_shape, macs, params, eff_m_cycles, scratch, note))

    peak_live_bytes = 0
    for step in range(len(ops)):
        live_bytes = 0
        for tid in activation_ids:
            b = tensor_birth.get(tid, 999999)
            d = tensor_death.get(tid, -1)
            if b <= step <= d:
                shape = t_details[tid]["shape"]
                dtype_sz = np.dtype(t_details[tid]["dtype"]).itemsize
                live_bytes += ((int(np.prod(shape)) * dtype_sz + 15) & ~15)
        peak_live_bytes = max(peak_live_bytes, live_bytes)

    est_arena_kb = (peak_live_bytes + max_scratch_bytes + 48 * 1024) / 1024.0
    est_det_ms = total_cycles_m * (1000.0 / 240.0) + 25.0
    total_ms = est_det_ms + include_intent_ms

    if verbose:
        print(f"{'Op':>3} | {'Type':<23} | {'In Shape':<16} | {'Out Shape':<15} | {'MACs':>10} | {'Params':>7} | {'Est ms':>6} | {'Path'}")
        print("-" * 116)
        for st, nm, ish, osh, mc, pr, cyc, sc, nt in layer_logs:
            ms_l = cyc * (1000.0 / 240.0)
            print(f"{st:>3} | {nm:<23} | {str(ish):<16} | {str(osh):<15} | {mc:>10,} | {pr:>7,} | {ms_l:>6.1f} | {nt}")
        print("-" * 116)
        print(f"Model File Size   : {len(tflite_bytes):,} bytes ({len(tflite_bytes)/1024:.1f} KB)")
        print(f"Total Parameters  : {total_params:,} / 200,000 ({total_params/2000:.1f}%)")
        print(f"Total MACs        : {total_macs/1e6:.2f} M MACs")
        print(f"Est Peak Arena    : {est_arena_kb:.0f} KB (Peak Live: {peak_live_bytes/1024:.0f} KB + Scratch: {max_scratch_bytes/1024:.0f} KB | Limit: 2048 KB)")
        print(f"Est Detect Time   : {est_det_ms:.0f} ms (~{est_det_ms/1000:.2f} s)")
        print(f"Est Total Time    : {total_ms:.0f} ms (Detect + Intent {include_intent_ms:.0f} ms | Limit: 5000 ms)")
        print(f"Required Ops ({len(unique_ops)}): {[OP_TO_RESOLVER.get(o, 'UNSUPPORTED:'+o) for o in unique_ops]}")
        if unsupported_ops:
            print(f"[CRITICAL WARNING] Unsupported TFLM ops: {unsupported_ops}")

    return {
        "tflite_bytes": len(tflite_bytes),
        "params": total_params,
        "macs_m": total_macs / 1e6,
        "arena_kb": est_arena_kb,
        "peak_live_kb": peak_live_bytes / 1024.0,
        "scratch_kb": max_scratch_bytes / 1024.0,
        "det_ms": est_det_ms,
        "total_ms": total_ms,
        "ops": unique_ops,
        "unsupported_ops": unsupported_ops,
    }


if __name__ == "__main__":
    cc_text = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline\main\models\det_model.cc").read_text(encoding="utf-8")
    b = bytes(int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{2})", cc_text))
    print("=== CALIBRATION CHECK: BTC BASELINE det_model.cc (Measured Real Board = 1389 ms, ~1500 KB arena) ===")
    simulate_tflite_esp32s3(b)
