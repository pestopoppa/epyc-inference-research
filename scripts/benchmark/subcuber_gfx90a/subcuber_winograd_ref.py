"""One-level row-major Winograd. Shapes are (M,N,K), inputs (M,K),(K,N)."""

import numpy as np

# Wave 7 A100 screen at 50a37cb1c, including both primary MI210 shapes.
SHAPES = [
    (4096, 13824, 5120),
    (8192, 8192, 8192),
    (2048,) * 3,
    (4096,) * 3,
    (4096, 5120, 5120),
    (8192, 5120, 5120),
]


def eligible(m, n, k):
    return m >= 128 and not (m | n | k) & 1


def cubic(a, b, dtype=np.float32):
    return a.astype(dtype, copy=False) @ b.astype(dtype, copy=False)


def quadrants(x):
    top, bottom = np.split(x, 2)
    return (*np.split(top, 2, axis=1), *np.split(bottom, 2, axis=1))


def low_fusion(left, right, mode="fp16"):
    """fp64 checks the identity. naive rounds each input addition to half."""
    dtype = {"fp64": np.float64, "fp16": np.float32, "naive": np.float16}[mode]
    m, k = left.shape
    depth, n = right.shape
    if depth != k or min(m, n, k) < 1:
        raise ValueError("invalid GEMM shape")
    compute = np.float64 if mode == "fp64" else np.float32
    if mode != "fp64":
        left, right = (
            left.astype(np.float16, copy=False),
            right.astype(np.float16, copy=False),
        )
    if not eligible(m, n, k):
        return cubic(left, right, compute)
    a, b, c, d = quadrants(left.astype(dtype, copy=False))
    e, f, g, h = quadrants(right.astype(dtype, copy=False))
    s1 = c + d
    s2 = s1 - a
    s3 = a - c
    s4 = b - s2
    t1 = f - e
    t2 = h - t1
    t3 = h - f
    t4 = t2 - g

    def product(x, y):
        if mode != "fp64":
            x, y = x.astype(np.float16, copy=False), y.astype(np.float16, copy=False)
        return cubic(x, y, compute)

    m1, m2, m3, m4 = product(a, e), product(b, g), product(s4, h), product(d, t4)
    m5, m6, m7 = product(s1, t1), product(s2, t2), product(s3, t3)
    u1 = m1 + m2
    u2 = m1 + m6
    u3 = u2 + m7
    u4 = u2 + m5
    u5 = u4 + m3
    u6 = u3 - m4
    u7 = u3 + m5
    return np.block([[u1, u5], [u6, u7]])


def model(m, n, k):
    """MI210 idealized streaming bytes, no inter-kernel cache or launch costs.
    Assume 120 TFLOP/s and 1.6 TB/s. Each GEMM reads each operand once.
    """
    base = 2 * m * n * k
    inputs = 2 * (m * k + k * n)
    output = 4 * m * n
    # Fused presums read four quarters and write four per matrix.
    # Assembly reads seven FP32 products and writes four quarters.
    fused = 2 * inputs + 11 * output // 4
    sub = 7 * base // 8
    return {
        "mnk": [m, n, k],
        "cubic_flops": base,
        "gemm_flops": sub,
        "sum_flops": m * k + k * n + 7 * m * n // 4,
        "cubic_bytes": inputs + output,
        "fused_sum_bytes": fused,
        "low_fusion_bytes": fused + 7 * (inputs + output) // 4,
        "cubic_compute_ms": base / 120e9,
        "gemm_compute_ms": sub / 120e9,
        "fused_sum_hbm_ms": fused / 1.6e9,
    }


def canary(k):
    # Keep full reduction depth, sample output extent. Bound applies to this
    # distribution only. Compare against identical half-representable operands.
    rng = np.random.default_rng(141)
    a, b = [
        rng.uniform(-0.125, 0.125, size=shape).astype(np.float16)
        for shape in ((128, k), (64, k))
    ]
    b = b.T.copy()
    result = low_fusion(a, b)
    ref = cubic(a, b)
    exact = cubic(a, b, np.float64)

    def err(x, y):
        return float(np.max(np.abs(x - y)))

    metrics = {
        "mnk": [128, 64, k],
        "fp64_identity": err(low_fusion(a, b, "fp64"), exact),
        "max_abs_err": err(result, ref),
        "vs_double": err(result, exact),
        "naive_err": err(low_fusion(a, b, "naive"), ref),
    }
    if not (
        metrics["fp64_identity"] <= 1e-11
        and metrics["max_abs_err"] <= 0.01
        and metrics["vs_double"] <= 0.01
    ):
        raise ArithmeticError(metrics)
    return metrics
