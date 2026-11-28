"""
YOLO-Micro ReLU6 Architecture for ESP32-S3 (<= 200K params, INT8 QAT-ready, 100% TFLite Micro compatible).
- Selective L1-importance pruning & loading from ImageNet-pretrained MobileNetV2 (IMAGENET1K_V2).
- All DWConv / 3x3 Conv channels aligned to multiples of 16 for esp-nn PIE SIMD fast-paths.
- Conv+BN fusion + PyTorch FakeQuantize QAT -> exact 1-to-1 Keras weight transfer -> TFLite INT8 -> det_model.cc/.h.
"""
import copy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm


def fuse_conv_bn_pair(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        w = conv.weight.detach().clone()
        b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device)
        gamma = bn.weight.detach()
        beta = bn.bias.detach()
        mean = bn.running_mean.detach()
        var = bn.running_var.detach()
        scale = gamma / torch.sqrt(var + bn.eps)
        fused.weight.copy_(w * scale.view(-1, 1, 1, 1))
        fused.bias.copy_((b - mean) * scale + beta)
    return fused


class ConvBNReLU6(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, groups=1, act=True):
        super().__init__()
        self.tf_same_asym = (s == 2 and k == 3)
        p = 0 if self.tf_same_asym else (k // 2)
        self.conv = nn.Conv2d(in_c, out_c, k, stride=s, padding=p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU6(inplace=True) if act else nn.Identity()

    def forward(self, x):
        if self.tf_same_asym:
            # Matches TensorFlow/Keras padding="same" on even spatial dims with k=3, s=2
            x = nn.functional.pad(x, (0, 1, 0, 1))
        return self.act(self.bn(self.conv(x)))


class FusedConvReLU6(nn.Module):
    """Fused Conv2d(+bias) + optional FakeQuantize + ReLU6, used for QAT & clean Keras parity."""
    def __init__(self, conv: nn.Conv2d, act=True, qat=False, fq_w=None, fq_a=None, tf_same_asym=False):
        super().__init__()
        self.conv = conv
        self.tf_same_asym = tf_same_asym
        self.act = nn.ReLU6(inplace=True) if act else nn.Identity()
        self.qat = qat
        self.fq_w = fq_w
        self.fq_a = fq_a

    def forward(self, x):
        if self.tf_same_asym:
            x = nn.functional.pad(x, (0, 1, 0, 1))
        w = self.fq_w(self.conv.weight) if (self.qat and self.fq_w is not None) else self.conv.weight
        y = nn.functional.conv2d(
            x, w, self.conv.bias,
            stride=self.conv.stride, padding=self.conv.padding,
            dilation=self.conv.dilation, groups=self.conv.groups
        )
        y = self.act(y)
        if self.qat and self.fq_a is not None:
            y = self.fq_a(y)
        return y


class InvResBlock(nn.Module):
    def __init__(self, in_c, hid_c, out_c, s=1):
        super().__init__()
        self.use_res = (s == 1 and in_c == out_c)
        layers = []
        if hid_c != in_c:
            layers.append(ConvBNReLU6(in_c, hid_c, k=1, s=1, act=True))
        layers.append(ConvBNReLU6(hid_c, hid_c, k=3, s=s, groups=hid_c, act=True))
        layers.append(ConvBNReLU6(hid_c, out_c, k=1, s=1, act=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        y = self.block(x)
        return (x + y) if self.use_res else y


class FusedInvResBlock(nn.Module):
    def __init__(self, block_list, use_res, qat=False, fq_add=None):
        super().__init__()
        self.block = nn.Sequential(*block_list)
        self.use_res = use_res
        self.qat = qat
        self.fq_add = fq_add

    def forward(self, x):
        y = self.block(x)
        if self.use_res:
            y = x + y
            if self.qat and self.fq_add is not None:
                y = self.fq_add(y)
        return y


class YOLOMicroESP32(nn.Module):
    """
    Hybrid Selective-Pretrained MobileNetV2 Backbone + SPPF-Light + FPN(P3+P4) -> [B, 12, 30, 40].
    All DWConv channels are multiples of 16 (16, 48, 96, 192) for ESP32-S3 esp-nn SIMD fast-paths.
    """
    def __init__(self, num_classes=7, head_channels=64, extra_p4=True):
        super().__init__()
        self.num_classes = num_classes
        self.head_channels = head_channels
        self.extra_p4 = extra_p4
        # Backbone (selective channels from MV2 features[0..10])
        self.stem = ConvBNReLU6(3, 16, k=3, s=2, act=True)          # 120x160x16
        self.b1 = InvResBlock(16, 16, 16, s=1)                       # 120x160x16
        self.b2 = InvResBlock(16, 48, 24, s=2)                       # 60x80x24
        self.b3 = InvResBlock(24, 48, 24, s=1)                       # 60x80x24
        self.b4 = InvResBlock(24, 96, 32, s=2)                       # 30x40x32
        self.b5 = InvResBlock(32, 96, 32, s=1)                       # 30x40x32
        self.b6 = InvResBlock(32, 96, 32, s=1)                       # 30x40x32 (P3)
        self.b7 = InvResBlock(32, 192, 64, s=2)                      # 15x20x64
        self.b8 = InvResBlock(64, 192, 64, s=1)                      # 15x20x64
        self.b9 = InvResBlock(64, 192, 64, s=1)                      # 15x20x64 (P4)
        if extra_p4:
            self.b10 = InvResBlock(64, 192, 64, s=1)                 # 15x20x64 (P4 deep)

        # SPPF-Light at P4 (15x20)
        self.sppf_in = ConvBNReLU6(64, 32, k=1, s=1, act=True)
        self.pool5 = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.sppf_out = ConvBNReLU6(96, 32, k=1, s=1, act=True)

        # Top-down FPN fusion P4 (upsampled to 30x40) + P3 (30x40x32) -> 64ch -> head_channels
        self.up = nn.Upsample(size=(30, 40), mode="nearest")
        self.neck_proj = ConvBNReLU6(64, head_channels, k=1, s=1, act=True)
        self.neck_dw = ConvBNReLU6(head_channels, head_channels, k=3, s=1, groups=head_channels, act=True)
        self.neck_pw = ConvBNReLU6(head_channels, head_channels, k=1, s=1, act=True)
        self.head = nn.Conv2d(head_channels, 5 + num_classes, kernel_size=1, stride=1, padding=0, bias=True)

        # Stable YOLO objectness/size bias init
        nn.init.constant_(self.head.bias[0], -2.0)
        nn.init.constant_(self.head.bias[3:5], -2.0)

    def forward(self, x):
        x = self.stem(x)
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.b5(x)
        p3 = self.b6(x)
        x = self.b7(p3)
        x = self.b8(x)
        x = self.b9(x)
        p4 = self.b10(x) if hasattr(self, "b10") else x

        s0 = self.sppf_in(p4)
        s1 = self.pool5(s0)
        s2 = self.pool5(s1)
        p4_ctx = self.sppf_out(torch.cat([s0, s1, s2], dim=1))
        up = self.up(p4_ctx)
        f = self.neck_proj(torch.cat([p3, up], dim=1))
        f = self.neck_dw(f)
        f = self.neck_pw(f)
        return self.head(f)

    def load_selective_imagenet_mv2(self):
        """Selectively prune & copy ImageNet MobileNetV2_Weights.IMAGENET1K_V2 weights by L1 importance."""
        mv2 = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V2).eval()
        feats = mv2.features

        def top_k_idx(conv_w, k):
            if k >= conv_w.shape[0]:
                return torch.arange(conv_w.shape[0])
            scores = conv_w.detach().abs().sum(dim=(1, 2, 3))
            idx = torch.topk(scores, k=k, largest=True).indices.sort().values
            return idx

        def copy_bn(dst_bn, src_bn, idx):
            with torch.no_grad():
                dst_bn.weight.copy_(src_bn.weight[idx])
                dst_bn.bias.copy_(src_bn.bias[idx])
                dst_bn.running_mean.copy_(src_bn.running_mean[idx])
                dst_bn.running_var.copy_(src_bn.running_var[idx])

        with torch.no_grad():
            # Stem: features[0][0] (3->32) -> select top 16
            src_c0, src_bn0 = feats[0][0], feats[0][1]
            idx_stem = top_k_idx(src_c0.weight, 16)
            self.stem.conv.weight.copy_(src_c0.weight[idx_stem])
            copy_bn(self.stem.bn, src_bn0, idx_stem)

            # b1 (expand=1): features[1].conv = [ConvBNReLU(32,32,g=32), Conv2d(32,16), BN(16)]
            src_dw1, src_bn_dw1 = feats[1].conv[0][0], feats[1].conv[0][1]
            src_pw1, src_bn_pw1 = feats[1].conv[1], feats[1].conv[2]
            self.b1.block[0].conv.weight.copy_(src_dw1.weight[idx_stem])
            copy_bn(self.b1.block[0].bn, src_bn_dw1, idx_stem)
            self.b1.block[1].conv.weight.copy_(src_pw1.weight[:, idx_stem])
            copy_bn(self.b1.block[1].bn, src_bn_pw1, torch.arange(16))

            # Helper for InvertedResidual blocks features[2..9]
            # src.conv layout: [0]=Conv1x1_exp+BN+ReLU6, [1]=DWConv3x3+BN+ReLU6, [2]=Conv1x1_proj, [3]=BN
            def copy_inv(dst_inv, src_inv, in_idx, hid_k, out_k):
                sc_exp, sbn_exp = src_inv.conv[0][0], src_inv.conv[0][1]
                sc_dw, sbn_dw = src_inv.conv[1][0], src_inv.conv[1][1]
                sc_pw, sbn_pw = src_inv.conv[2], src_inv.conv[3]

                # Select top hid_k expansion channels considering both expand & dw norm
                w_exp_in = sc_exp.weight[:, in_idx]
                exp_score = w_exp_in.abs().sum(dim=(1, 2, 3)) * sc_dw.weight.abs().sum(dim=(1, 2, 3))
                hid_idx = torch.topk(exp_score, k=hid_k, largest=True).indices.sort().values if hid_k < w_exp_in.shape[0] else torch.arange(w_exp_in.shape[0])
                out_idx = torch.arange(out_k)

                dst_inv.block[0].conv.weight.copy_(w_exp_in[hid_idx])
                copy_bn(dst_inv.block[0].bn, sbn_exp, hid_idx)

                dst_inv.block[1].conv.weight.copy_(sc_dw.weight[hid_idx])
                copy_bn(dst_inv.block[1].bn, sbn_dw, hid_idx)

                dst_inv.block[2].conv.weight.copy_(sc_pw.weight[out_idx][:, hid_idx])
                copy_bn(dst_inv.block[2].bn, sbn_pw, out_idx)
                return out_idx

            idx16 = torch.arange(16)
            idx24 = copy_inv(self.b2, feats[2], idx16, 48, 24)
            idx24 = copy_inv(self.b3, feats[3], idx24, 48, 24)
            idx32 = copy_inv(self.b4, feats[4], idx24, 96, 32)
            idx32 = copy_inv(self.b5, feats[5], idx32, 96, 32)
            idx32 = copy_inv(self.b6, feats[6], idx32, 96, 32)
            idx64 = copy_inv(self.b7, feats[7], idx32, 192, 64)
            idx64 = copy_inv(self.b8, feats[8], idx64, 192, 64)
            copy_inv(self.b9, feats[9], idx64, 192, 64)
            if hasattr(self, "b10"):
                copy_inv(self.b10, feats[10], idx64, 192, 64)
        print("[OK] Selectively loaded ImageNet MobileNetV2_V2 weights into YOLOMicroESP32 backbone!")

    def load_mobilenet_v2_pretrained(self):
        """Alias for load_selective_imagenet_mv2."""
        return self.load_selective_imagenet_mv2()


class FusedYOLOMicroQAT(nn.Module):
    """Fused Conv+BN model with TFLite-aligned FakeQuantize modules for QAT & direct Keras export."""
    def __init__(self, src_model: YOLOMicroESP32, enable_qat=False):
        super().__init__()
        from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver, MovingAveragePerChannelMinMaxObserver

        def make_fq_w(ch):
            return FakeQuantize(
                observer=MovingAveragePerChannelMinMaxObserver,
                quant_min=-127, quant_max=127, dtype=torch.qint8,
                qscheme=torch.per_channel_symmetric, ch_axis=0,
            )

        def make_fq_a(fixed_0_6=False):
            fq = FakeQuantize(
                observer=MovingAverageMinMaxObserver,
                quant_min=-128, quant_max=127, dtype=torch.qint8,
                qscheme=torch.per_tensor_affine,
            )
            return fq

        def fuse_cbr(cbr: ConvBNReLU6, act=True):
            fc = fuse_conv_bn_pair(cbr.conv, cbr.bn)
            return FusedConvReLU6(
                fc, act=act, qat=enable_qat, fq_w=make_fq_w(fc.out_channels),
                fq_a=make_fq_a(), tf_same_asym=cbr.tf_same_asym
            )

        def fuse_inv(inv: InvResBlock):
            bl = []
            for m in inv.block:
                is_act = not isinstance(m.act, nn.Identity)
                bl.append(fuse_cbr(m, act=is_act))
            return FusedInvResBlock(bl, inv.use_res, qat=enable_qat, fq_add=make_fq_a())

        self.qat = enable_qat
        self.fq_in = make_fq_a()
        self.stem = fuse_cbr(src_model.stem, True)
        self.b1 = fuse_inv(src_model.b1)
        self.b2 = fuse_inv(src_model.b2)
        self.b3 = fuse_inv(src_model.b3)
        self.b4 = fuse_inv(src_model.b4)
        self.b5 = fuse_inv(src_model.b5)
        self.b6 = fuse_inv(src_model.b6)
        self.b7 = fuse_inv(src_model.b7)
        self.b8 = fuse_inv(src_model.b8)
        self.b9 = fuse_inv(src_model.b9)
        if hasattr(src_model, "b10"):
            self.b10 = fuse_inv(src_model.b10)

        self.sppf_in = fuse_cbr(src_model.sppf_in, True)
        self.pool5 = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.sppf_out = fuse_cbr(src_model.sppf_out, True)
        self.up = nn.Upsample(size=(30, 40), mode="nearest")
        self.neck_proj = fuse_cbr(src_model.neck_proj, True)
        self.neck_dw = fuse_cbr(src_model.neck_dw, True)
        self.neck_pw = fuse_cbr(src_model.neck_pw, True)

        head_copy = copy.deepcopy(src_model.head)
        self.head = FusedConvReLU6(head_copy, act=False, qat=enable_qat, fq_w=make_fq_w(head_copy.out_channels), fq_a=make_fq_a())

    def set_qat(self, enabled: bool):
        self.qat = enabled
        for m in self.modules():
            if hasattr(m, "qat"):
                m.qat = enabled

    def forward(self, x):
        if self.qat:
            x = self.fq_in(x)
        x = self.stem(x)
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.b5(x)
        p3 = self.b6(x)
        x = self.b7(p3)
        x = self.b8(x)
        x = self.b9(x)
        p4 = self.b10(x) if hasattr(self, "b10") else x

        s0 = self.sppf_in(p4)
        s1 = self.pool5(s0)
        s2 = self.pool5(s1)
        p4_ctx = self.sppf_out(torch.cat([s0, s1, s2], dim=1))
        up = self.up(p4_ctx)
        f = self.neck_proj(torch.cat([p3, up], dim=1))
        f = self.neck_dw(f)
        f = self.neck_pw(f)
        return self.head(f)


def export_fused_to_keras_and_tflite(fused_model: FusedYOLOMicroQAT, rep_imgs_nhwc_01, out_tflite_path: Path, verify_parity=True):
    """Build exact 1-to-1 Keras model, copy fused PyTorch weights, assert FP32 parity, quantize to INT8 TFLite."""
    import tensorflow as tf

    fused_model.eval()
    prev_qat = fused_model.qat
    fused_model.set_qat(False)

    class ResizeNearest(tf.keras.layers.Layer):
        def __init__(self, target_hw, **kwargs):
            super().__init__(**kwargs)
            self.target_hw = tuple(target_hw)
        def call(self, x):
            return tf.image.resize(x, self.target_hw, method="nearest")

    def add_fused_conv(x, fc: FusedConvReLU6, name_prefix):
        c = fc.conv
        out_c, in_per_g, kh, kw = c.weight.shape
        is_dw = (c.groups == out_c and c.in_channels == out_c)
        if is_dw:
            layer = tf.keras.layers.DepthwiseConv2D(
                (kh, kw), strides=c.stride, padding="same", use_bias=True, name=f"{name_prefix}_dw"
            )
            y = layer(x)
            # PyTorch DW: [out_c, 1, kh, kw] -> Keras DW: [kh, kw, out_c, 1]
            w_np = c.weight.detach().cpu().numpy().transpose(2, 3, 0, 1)
            b_np = c.bias.detach().cpu().numpy()
            layer.set_weights([w_np, b_np])
        else:
            layer = tf.keras.layers.Conv2D(
                out_c, (kh, kw), strides=c.stride, padding="same", use_bias=True, name=f"{name_prefix}_conv"
            )
            y = layer(x)
            # PyTorch Conv2d: [out_c, in_c, kh, kw] -> Keras Conv2D: [kh, kw, in_c, out_c]
            w_np = c.weight.detach().cpu().numpy().transpose(2, 3, 1, 0)
            b_np = c.bias.detach().cpu().numpy()
            layer.set_weights([w_np, b_np])
        if not isinstance(fc.act, nn.Identity):
            y = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_relu6")(y)
        return y

    def add_inv(x, finv: FusedInvResBlock, prefix):
        h = x
        for i, fc in enumerate(finv.block):
            h = add_fused_conv(h, fc, f"{prefix}_{i}")
        if finv.use_res:
            h = tf.keras.layers.Add(name=f"{prefix}_add")([x, h])
        return h

    inp = tf.keras.Input(shape=(240, 320, 3), batch_size=1, name="input")
    x = add_fused_conv(inp, fused_model.stem, "stem")
    x = add_inv(x, fused_model.b1, "b1")
    x = add_inv(x, fused_model.b2, "b2")
    x = add_inv(x, fused_model.b3, "b3")
    x = add_inv(x, fused_model.b4, "b4")
    x = add_inv(x, fused_model.b5, "b5")
    p3 = add_inv(x, fused_model.b6, "b6")
    x = add_inv(p3, fused_model.b7, "b7")
    x = add_inv(x, fused_model.b8, "b8")
    x = add_inv(x, fused_model.b9, "b9")
    if hasattr(fused_model, "b10"):
        x = add_inv(x, fused_model.b10, "b10")
    p4 = x

    s0 = add_fused_conv(p4, fused_model.sppf_in, "sppf_in")
    s1 = tf.keras.layers.MaxPool2D(pool_size=5, strides=1, padding="same", name="sppf_p1")(s0)
    s2 = tf.keras.layers.MaxPool2D(pool_size=5, strides=1, padding="same", name="sppf_p2")(s1)
    p4_ctx = add_fused_conv(tf.keras.layers.Concatenate(axis=-1)([s0, s1, s2]), fused_model.sppf_out, "sppf_out")
    up = ResizeNearest((30, 40), name="fpn_up")(p4_ctx)
    f = add_fused_conv(tf.keras.layers.Concatenate(axis=-1)([p3, up]), fused_model.neck_proj, "neck_proj")
    f = add_fused_conv(f, fused_model.neck_dw, "neck_dw")
    f = add_fused_conv(f, fused_model.neck_pw, "neck_pw")
    out = add_fused_conv(f, fused_model.head, "head")
    km = tf.keras.Model(inp, out)

    if verify_parity:
        rng = np.random.default_rng(42)
        test_nhwc = rng.random((1, 240, 320, 3), dtype=np.float32)
        with torch.no_grad():
            pt_in = torch.from_numpy(test_nhwc.transpose(0, 3, 1, 2))
            pt_out = fused_model.cpu()(pt_in).numpy().transpose(0, 2, 3, 1)
        kr_out = km(test_nhwc, training=False).numpy()
        max_diff = float(np.abs(pt_out - kr_out).max())
        print(f"[PARITY CHECK] Max |PyTorch_Fused - Keras_FP32| = {max_diff:.2e}")
        assert max_diff < 5e-4, f"Keras weight copy mismatch! max_diff={max_diff}"

    def rep_gen():
        for im in rep_imgs_nhwc_01:
            yield [im[None].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(km)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()
    out_tflite_path = Path(out_tflite_path)
    out_tflite_path.parent.mkdir(parents=True, exist_ok=True)
    out_tflite_path.write_bytes(tflite_bytes)
    print(f"[EXPORT] Saved INT8 TFLite -> {out_tflite_path} ({len(tflite_bytes):,} bytes)")

    fused_model.set_qat(prev_qat)
    return tflite_bytes


def export_to_c_arrays(tflite_bytes: bytes, out_dir: Path, name="det_model"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = ",\n".join(
        "  " + ", ".join(f"0x{b:02x}" for b in tflite_bytes[i:i + 16])
        for i in range(0, len(tflite_bytes), 16)
    )
    (out_dir / f"{name}.h").write_text(
        f"#pragma once\nextern const unsigned char {name}[];\nextern const unsigned int {name}_len;\n",
        encoding="utf-8",
    )
    (out_dir / f"{name}.cc").write_text(
        f'#include "{name}.h"\nalignas(16) const unsigned char {name}[] = {{\n{rows}\n}};\nconst unsigned int {name}_len = {len(tflite_bytes)};\n',
        encoding="utf-8",
    )
    print(f"[C-EXPORT] Wrote {out_dir / (name + '.cc')} & .h ({len(tflite_bytes):,} bytes)")
