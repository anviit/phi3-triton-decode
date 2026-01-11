import triton
import triton.language as tl
import math


@triton.jit
def decode_attention_kernel_v1(
    Q, K, V, O,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_ob, stride_oh, stride_od,
    T,
    HEADS_PER_KV: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)

    # -----------------------------
    # program → (batch, query head)
    # -----------------------------
    Hq = stride_qb // stride_qh
    b = pid // Hq
    hq = pid % Hq
    kv_h = hq // HEADS_PER_KV

    # -----------------------------
    # dimension setup
    # -----------------------------
    offs_d = tl.arange(0, D_PAD)
    mask_d = offs_d < D

    # -----------------------------
    # load Q
    # -----------------------------
    q_ptr = Q + b * stride_qb + hq * stride_qh + offs_d * stride_qd
    q = tl.load(q_ptr, mask=mask_d, other=0.0)

    # -----------------------------
    # online softmax state
    # -----------------------------
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D_PAD], dtype=tl.float32)

    scale = 1.0 / math.sqrt(D)

    # =============================
    # main sequence loop
    # =============================
    for t in range(0, T, BLOCK_T):
        offs_t = t + tl.arange(0, BLOCK_T)
        mask_t = offs_t < T

        # ---- load K ----
        k_ptr = (
            K
            + b * stride_kb
            + kv_h * stride_kh
            + offs_t[:, None] * stride_kt
            + offs_d[None, :] * stride_kd
        )
        k = tl.load(
            k_ptr,
            mask=mask_t[:, None] & mask_d[None, :],
            other=0.0,
        )

        # ---- compute scores ----
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(mask_t, scores, -float("inf"))
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)

        alpha = tl.exp(m_i - m_new)
        exp_scores = tl.exp(scores - m_new)

        # ---- load V ----
        v_ptr = (
            V
            + b * stride_vb
            + kv_h * stride_vh
            + offs_t[:, None] * stride_vt
            + offs_d[None, :] * stride_vd
        )
        v = tl.load(
            v_ptr,
            mask=mask_t[:, None] & mask_d[None, :],
            other=0.0,
        )

        # ---- update accumulators ----
        l_i = l_i * alpha + tl.sum(exp_scores, axis=0)
        acc = acc * alpha + tl.sum(
            v * exp_scores[:, None], axis=0
        )

        m_i = m_new

    # -----------------------------
    # normalize + store
    # -----------------------------
    acc = acc / l_i

    out_ptr = O + b * stride_ob + hq * stride_oh + offs_d * stride_od
    tl.store(out_ptr, acc, mask=mask_d)

