"""QSA 机制演示，运行 python3 qsa_demo.py 即可，仅依赖 NumPy。

直接构造打分前的索引 Q、已压缩的索引 K 和主路 Q/K/V，省略投影、归一化与旋转。
用 FP64 检查位置选择、分页读取和归约的数学等价性，不作为模型或设备精度验收。
图 4 的参数取自 Qwen4-35B-A3B 的 text_config，按 BF16 存储计算理论读量。
https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json
"""

import numpy as np


GROUP = 4
BUDGET = 2048 // GROUP  # indexer_budget 以位置计，Top-K 以完整组计。
INDEX_HEADS, INDEX_DIM = 4, 128
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
PAGE = 128


def select(index_q, compressed_k, length, budget=BUDGET):
    """length 包含当前 token。只给可见的完整组打分，每个头先 ReLU 再求和。"""
    complete = length // GROUP
    dots = compressed_k[:complete] @ index_q.T
    scores = np.maximum(dots, 0).sum(axis=1) / np.sqrt(index_q.shape[1])
    # 为方便阅读，用全排序模拟 TopK。同分时只在本演示中约定较小组号优先。
    groups = np.argsort(-scores, kind="stable")[:budget]
    tokens = (GROUP * groups[:, None] + np.arange(GROUP)).ravel()
    tail = np.arange(GROUP * complete, length)
    return np.concatenate((tokens, tail))


def attention(q, k, v, keep=None):
    """单个主路查询头，取门控和输出投影之前的结果。True 表示允许访问。"""
    logits = np.einsum("ij,j->i", k, q) / np.sqrt(q.size)
    if keep is not None:
        logits = np.where(keep, logits, -np.inf)
    weights = np.exp(logits - logits.max())
    return np.einsum("i,ij->j", weights / weights.sum(), v)


def paged_online(q, k_pages, v_pages, page_table, tokens, tile=64):
    """只读取选中的位置。每次合并一片的最大值、指数和与未归一化输出。"""
    m, normalizer, acc = -np.inf, 0.0, np.zeros_like(q)
    for start in range(0, len(tokens), tile):
        page, offset = np.divmod(tokens[start : start + tile], PAGE)
        physical = page_table[page]
        k = k_pages[physical, offset]
        v = v_pages[physical, offset]
        logits = np.einsum("ij,j->i", k, q) / np.sqrt(q.size)
        new_m = max(m, logits.max())
        rescale = np.exp(m - new_m)
        weights = np.exp(logits - new_m)
        normalizer = rescale * normalizer + weights.sum()
        acc = rescale * acc + np.einsum("i,ij->j", weights, v)
        m = new_m
    return acc / normalizer


def check_split_merge(q, k, v, tokens, length, expected):
    """复算 5.4 节的分片边界与 log2 合并公式。每片至多一个 64 列块。"""
    tile = 64
    width = BUDGET * GROUP + GROUP - 1
    splits = min(64, (width + tile - 1) // tile)
    lse = np.full(splits, -np.inf)
    partial = np.zeros((splits, q.size))
    for i in range(splits):
        cols = tokens[i * tile : (i + 1) * tile]
        if not cols.size:
            continue
        scores = np.einsum("ij,j->i", k[cols], q) * np.log2(np.e) / np.sqrt(q.size)
        weights = np.exp2(scores - scores.max())
        lse[i] = scores.max() + np.log2(weights.sum())
        partial[i] = np.einsum("i,ij->j", weights / weights.sum(), v[cols])

    np.testing.assert_equal(splits, 33)
    np.testing.assert_equal(len(tokens[32 * tile :]), {2051: 3, 2052: 0}[length])
    np.testing.assert_equal(np.isneginf(lse[-1]), length == 2052)
    weights = np.exp2(lse - lse.max())
    merged = np.einsum("i,ij->j", weights / weights.sum(), partial)
    np.testing.assert_allclose(merged, expected, rtol=0, atol=1e-12)


def check_boundaries():
    rng = np.random.default_rng(42)
    n = 4096
    # 构造互异的优先级，并让第 512 号组分数最低，以观察尾部转为完整组的瞬间。
    priority = (rng.permutation(n // GROUP) + 1) / (n // GROUP)
    priority[BUDGET] = 0
    index_q = np.eye(INDEX_HEADS, INDEX_DIM)
    compressed_k = np.zeros((n // GROUP, INDEX_DIM))
    compressed_k[:, 0] = priority
    compressed_k[:, 1] = -2 * priority  # 若把 ReLU 移到求和之后，所有组都会同分。

    q = rng.standard_normal(HEAD_DIM)
    k, v = rng.standard_normal((2, n, HEAD_DIM))
    page_table = rng.permutation(n // PAGE)
    k_pages = np.empty((n // PAGE, PAGE, HEAD_DIM))
    v_pages = np.empty_like(k_pages)
    k_pages[page_table] = k.reshape(k_pages.shape)
    v_pages[page_table] = v.reshape(v_pages.shape)

    max_error = 0.0
    print("可见长度  完整组数  尾部长度  选中位置数")
    for length in (1, 3, 4, 2048, 2051, 2052, 2055, 4096):
        complete, tail = divmod(length, GROUP)
        tokens = select(index_q, compressed_k, length)
        # 独立按优先级阈值构造布尔掩码，覆盖未来位置和尾部位置。
        keep = np.arange(n) < length
        if complete > BUDGET:
            cutoff = np.sort(priority[:complete])[-BUDGET]
            keep[: complete * GROUP] = np.repeat(priority[:complete] >= cutoff, GROUP)
        np.testing.assert_array_equal(np.sort(tokens), np.flatnonzero(keep))
        print(f"{length:8d}  {complete:8d}  {tail:8d}  {len(tokens):10d}")

        dense = attention(q, k, v, keep)
        if length in (2051, 2052):
            check_split_merge(q, k, v, tokens, length, dense)
        sparse = attention(q, k[tokens], v[tokens])
        online = paged_online(q, k_pages, v_pages, page_table, tokens)
        for result in (sparse, online):
            np.testing.assert_allclose(result, dense, rtol=0, atol=1e-12)
            max_error = max(max_error, np.max(np.abs(result - dense)))
    print(f"两条路径相对稠密掩码的最大绝对误差 {max_error:.3e}")
    print("33 片合并检查通过，长度 2051、2052 的末片分别有 3、0 个位置")


def check_union():
    """两行共享一次读取。缩小预算为 2 组，使用标量 V 和等权注意力。"""
    compressed_k = np.array([[1, 0], [0, 1], [2, 2]])
    rows = [
        select(q[None, :], compressed_k, t + 1, budget=2)
        for t, q in enumerate(np.eye(2), start=12)
    ]
    union = np.union1d(*rows)
    # 模拟 UnionSparseGen 的掩码语义。按组号升序展示，每个块占 4 个槽。
    blocks = np.unique(union // GROUP)
    slots = (blocks[:, None] * GROUP + np.arange(GROUP)).ravel()
    bits = np.zeros(slots.shape, dtype=np.int32)
    for i, tokens in enumerate(rows):
        bits[np.isin(slots, tokens)] |= 1 << i
    np.testing.assert_array_equal(blocks, np.arange(4))
    np.testing.assert_array_equal(
        bits.reshape(-1, GROUP),
        [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [3, 2, 0, 0]],
    )
    print(f"并集 {len(union)} 个位置，{len(slots)} 个槽，exact {bits.tolist()}")
    q = np.zeros(1)
    k = np.zeros((len(slots), 1))
    v = slots[:, None].astype(float)
    for t, tokens in enumerate(rows, start=12):
        keep = (bits & (1 << (t - 12))) != 0
        np.testing.assert_array_equal(slots[keep], np.sort(tokens))
        exact = attention(q, k, v, keep).item()
        causal_only = attention(q, k, v, slots <= t).item()
        np.testing.assert_allclose(exact, {12: 56 / 9, 13: 8.5}[t], rtol=0, atol=1e-12)
        np.testing.assert_allclose(causal_only, t / 2, rtol=0, atol=1e-12)
        if np.isclose(exact, causal_only):
            raise AssertionError("并集反例应当区分逐行选组与仅按因果关系筛选")
        print(f"位置 {t}  逐行掩码 {exact:.6f}  仅因果掩码 {causal_only:.6f}")


def check_costs():
    """复算第七节的理论计数。只统计有效位置，不模拟设备的实际流量。"""

    def selected(length):
        groups, tail = divmod(length, GROUP)
        return GROUP * min(groups, BUDGET) + tail

    print("提示长度  稠密位置对  主路位置对  减少比例")
    for n, expected in [
        (2051, 2_104_326),
        (2052, 2_106_374),
        (4096, 6_295_552),
        (8192, 14_690_304),
    ]:
        dense = n * (n + 1) // 2
        sparse = sum(selected(length) for length in range(1, n + 1))
        np.testing.assert_equal(sparse, expected)
        print(f"{n:8d}  {dense:10d}  {sparse:10d}  {1 - sparse / dense:.5%}")

    unit = 2**20
    kv_bytes = 2 * KV_HEADS * HEAD_DIM * 2  # K 和 V，每元素 2 字节
    print("可见长度  主KV保留、索引读、主路读 (MiB)  索引、主路、稠密 (2^20 FLOPs)")
    for exponent in range(13, 21):
        length = 2**exponent
        groups = length // GROUP
        count = selected(length)
        index_read = groups * INDEX_DIM * 2
        main_read = count * kv_bytes
        index_ops = 2 * INDEX_HEADS * INDEX_DIM * groups
        main_ops = 4 * Q_HEADS * HEAD_DIM * count
        dense_ops = 4 * Q_HEADS * HEAD_DIM * length
        np.testing.assert_equal(index_read == main_read, length == 65536)
        np.testing.assert_equal(index_ops == main_ops, length == 131072)
        data = (length * kv_bytes, index_read, main_read, index_ops, main_ops, dense_ops)
        print(f"{length:8d}", *(f"{value / unit:9g}" for value in data))


if __name__ == "__main__":
    check_boundaries()
    check_union()
    check_costs()
