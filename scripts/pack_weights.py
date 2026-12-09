"""Pack an upstream DeepFilterNet3 ONNX export into weights/dfn3*.bin.

Usage: python pack_weights.py <dir with enc.onnx, erb_dec.onnx, df_dec.onnx> <out.bin>
Requires numpy and onnx. Extract models/DeepFilterNet3_onnx.tar.gz (dfn3_v1.bin) or
models/DeepFilterNet3_ll_onnx.tar.gz (dfn3_ll_v1.bin) from upstream first; NOTICE lists the
checksums. Tensors are resolved by graph node order, matching Weights::new in src/net.rs.
"""
import hashlib
import sys

import numpy as np
import onnx
from onnx import numpy_helper

C = 64
chunks = []


def load(path):
    g = onnx.load(path).graph
    t = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            t[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    return t, lambda *ops: [n for n in g.node if n.op_type in ops]


def emit(a, dtype):  # every tensor starts on a 64-byte boundary
    b = np.ascontiguousarray(a, dtype=dtype).tobytes()
    chunks.append(b + b"\0" * (-len(b) % 64))


def vec(x):  # FP32, padded to 16 for SIMD bias loads
    x = np.asarray(x, np.float32).reshape(-1)
    emit(np.concatenate([x, np.zeros(-len(x) % 16, np.float32)]), np.float32)


def mat(a):  # FP16 [n][k] -> [n / 16][k][16]
    a = np.asarray(a, np.float32)
    n, k = a.shape
    p = np.zeros((n + -n % 16, k), np.float32)
    p[:n] = a
    return p.reshape(-1, 16, k).transpose(0, 2, 1).reshape(-1).astype(np.float16)


def grouped(w):  # einsum gih -> per group [h][i]
    emit(np.concatenate([mat(g.T) for g in np.asarray(w, np.float32)]), np.float16)


def taps(w):  # depthwise [C or 1][1 or C][kt][3] -> [kt][3][C]
    w = np.asarray(w, np.float32)
    return w.reshape(C, w.shape[-2], w.shape[-1]).transpose(1, 2, 0).reshape(-1)


def gru(t, node):
    W, R, B = (t[i] for i in node.input[1:4])
    h3 = W.shape[1]
    emit(mat(W[0]), np.float16)
    emit(mat(R[0]), np.float16)
    # linear_before_reset: fold the z/r recurrent bias, keep the n-gate one inside r * (...).
    wb, rb = B.reshape(2, h3)
    bw, br = wb.copy(), np.zeros(h3, np.float32)
    bw[: 2 * h3 // 3] += rb[: 2 * h3 // 3]
    br[2 * h3 // 3 :] = rb[2 * h3 // 3 :]
    vec(bw)
    vec(br)


def main(model_dir, out):
    def pointwise(dw, p):  # depthwise taps, 1x1 matrix, folded batch-norm bias
        emit(taps(w(dw)), np.float32)
        emit(mat(w(p).reshape(C, C)), np.float16)
        vec(w(p, 2))

    t, nodes = load(f"{model_dir}/enc.onnx")
    w = lambda n, i=1: t[n.input[i]]
    conv, ein = nodes("Conv"), nodes("Einsum")
    emit(taps(w(conv[0])), np.float32)  # erb_conv0
    vec(w(conv[0], 2))
    for i in range(5):  # erb_conv1..3, df_conv0, df_conv1
        pointwise(conv[1 + 2 * i], conv[2 + 2 * i])
    grouped(w(ein[0]))  # df_fc_emb
    grouped(w(ein[1]))  # emb_gru.linear_in
    gru(t, nodes("GRU")[0])
    grouped(w(ein[2]))  # emb_gru.linear_out
    vec(t[nodes("MatMul")[0].input[1]])
    vec(t["lsnr_fc.0.bias"])

    t, nodes = load(f"{model_dir}/erb_dec.onnx")
    conv, ein = nodes("Conv", "ConvTranspose"), nodes("Einsum")
    grouped(w(ein[0]))
    for g in nodes("GRU"):
        gru(t, g)
    grouped(w(ein[1]))
    for i in range(3):  # pathway (scale, bias), then convt3 / convt2 / convt1
        vec(w(conv[3 * i]))
        vec(w(conv[3 * i], 2))
        pointwise(conv[3 * i + 1], conv[3 * i + 2])
    vec(w(conv[9]))
    vec(w(conv[9], 2))
    emit(taps(w(conv[10])), np.float32)  # conv0_out
    vec(w(conv[10], 2))

    t, nodes = load(f"{model_dir}/df_dec.onnx")
    ein = nodes("Einsum")
    grouped(w(ein[0]))
    for g in nodes("GRU"):
        gru(t, g)
    grouped(w(ein[1]))
    p1, p2 = nodes("Conv")
    w1, w2 = w(p1)[..., 0], w(p2).reshape(10, 10)
    for tap in range(5):  # fold the grouped 5x1 conv and the 1x1 conv per time tap
        full = np.zeros((10, C), np.float32)
        for g in range(2):
            full[5 * g : 5 * g + 5, 32 * g : 32 * g + 32] = w1[5 * g : 5 * g + 5, :, tap]
        emit(mat(w2 @ full), np.float16)
    vec(w(p2, 2))
    grouped(w(ein[2]))

    blob = b"".join(chunks)
    open(out, "wb").write(blob)
    print(len(blob), hashlib.sha256(blob).hexdigest())


main(*sys.argv[1:])
