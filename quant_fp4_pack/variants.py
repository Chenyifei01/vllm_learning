"""Reproducible TileLang schedules for the FP4 byte-stream experiments."""

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit(out_idx=None)
def candidate(
    unpack: bool,
    num_cores: int,
    tile: int,
    stages: int,
    method: str,
    cache: bool,
    unroll: int,
    mode: str = "standard",
):
    pairs = T.dynamic("pairs", dtype="int64")
    ni, no = (1, 2) if unpack else (2, 1)
    assert tile % (256 * unroll) == 0 and tile * stages * 3 <= 240 * 1024

    @T.macro
    def word_pack(src, dst, i):
        store_mask = S.pset(8, "PAT_VL128")
        for half in T.unroll(2):
            offset = i + half * 128
            v = S.vld(src[offset * 2])
            if method == "word32":
                a32 = S.vand(
                    T.reinterpret(v, "uint32x64"),
                    S.vdup(T.uint32(0x0F0F0F0F), T.uint32),
                )
                words = T.reinterpret(S.vor(a32, S.vshrs(a32, 4)), "uint16x128")
            else:
                a16 = S.vand(
                    T.reinterpret(v, "uint16x128"), S.vdup(T.uint16(0x0F0F), T.uint16)
                )
                words = S.vor(a16, S.vshrs(a16, 4))
            S.vsts(dst[offset], S.vpack(words), store_mask, dist="NORM_B8", extent=128)

    @T.macro
    def word_unpack(src, dst, i):
        packed = S.vld(src[i])
        mask16 = S.vdup(T.uint16(0x0F0F), T.uint16)
        lower = S.vunpack(packed, 0)
        upper = S.vunpack(packed, 1)
        first = S.vand(S.vor(lower, S.vshls(lower, 4)), mask16)
        second = S.vand(S.vor(upper, S.vshls(upper, 4)), mask16)
        S.vsts(dst[2 * i], T.reinterpret(first, "uint8x256"), dist="NORM_B8")
        S.vsts(dst[2 * i + 256], T.reinterpret(second, "uint8x256"), dist="NORM_B8")

    @T.macro
    def transform(src, dst):
        with T.SimdVF():
            mask = S.vdup(T.uint8(15), T.uint8)
            for group in T.serial(tile // (256 * unroll)):
                for j in T.unroll(unroll):
                    i = (group * unroll + j) * 256
                    if method == "word16" or method == "word32":
                        if unpack:
                            word_unpack(src, dst, i)
                        else:
                            word_pack(src, dst, i)
                    elif unpack:
                        v = S.vld(src[i + (tile if mode == "reuse" else 0)])
                        if method == "dual":
                            S.vst2(dst[2 * i], S.vand(v, mask), S.vshrs(v, 4))
                        else:
                            a, b = S.vintlv(S.vand(v, mask), S.vshrs(v, 4))
                            S.vsts(dst[2 * i], a, dist="NORM_B8")
                            S.vsts(dst[2 * i + 256], b, dist="NORM_B8")
                    else:
                        if method == "dual" or method == "mixed":
                            lo, hi = S.vld2(src[2 * i], dist="DINTLV_B8")
                        else:
                            lo, hi = S.vdintlv(
                                S.vld(src[2 * i]), S.vld(src[2 * i + 256])
                            )
                        if method == "base":
                            shifted = S.vshls(S.vand(hi, mask), 4)
                        else:
                            shifted = S.vshls(hi, 4)
                        S.vsts(dst[i], S.vor(S.vand(lo, mask), shifted), dist="NORM_B8")

    load = (
        "NOTALLOC_CLEAN"
        if mode == "clean"
        else "NOTALLOC_KEEP"
        if cache
        else "NORMAL_FV"
    )
    store = (
        "WBH_FV"
        if mode == "write"
        else "NORMAL_FV"
        if mode == "alloc"
        else "NOTALLOC_CI"
    )
    reuse = mode == "reuse"

    @T.macro
    def apply(src, dst, xf, yf, task):
        pos = T.int64(task) * tile
        size = T.cast(T.min(tile, pairs - pos), T.int32)
        if reuse:
            off = tile if unpack else 0
            T.copy(
                xf[pos * ni : (pos + size) * ni],
                src[off : off + size * ni],
                l2_cache_ctrl=load,
            )
            transform(src, src)
            T.copy(
                src[: size * no], yf[pos * no : (pos + size) * no], l2_cache_ctrl=store
            )
        elif mode == "aligned":
            T.copy(
                xf[pos * ni : (pos + tile) * ni], src[: tile * ni], l2_cache_ctrl=load
            )
            transform(src, dst)
            T.copy(
                dst[: tile * no], yf[pos * no : (pos + tile) * no], l2_cache_ctrl=store
            )
        else:
            T.copy(
                xf[pos * ni : (pos + size) * ni], src[: size * ni], l2_cache_ctrl=load
            )
            transform(src, dst)
            T.copy(
                dst[: size * no], yf[pos * no : (pos + size) * no], l2_cache_ctrl=store
            )

    @T.prim_func
    def fp4_bytes(x: T.Tensor[[pairs, ni], T.uint8], y: T.Tensor[[pairs, no], T.uint8]):
        xf = T.reshape(x, (pairs * ni,))
        yf = T.reshape(y, (pairs * no,))
        tasks = T.ceildiv(pairs, tile)
        grid = T.min(tasks, num_cores)
        if mode == "balance":
            grid = T.ceildiv(tasks, T.ceildiv(tasks, num_cores))
        with T.Kernel(grid) as core:
            src = T.alloc_shared((tile * (2 if reuse else ni),), T.uint8)
            dst = T.alloc_shared((1 if reuse else tile * no,), T.uint8)
            T.annotate_buffer_versions({src: stages, dst: stages})
            if mode == "direct":
                apply(src, dst, xf, yf, core)
            elif mode == "pipeline" or mode == "contiguous":
                rounds = T.ceildiv(tasks, num_cores)
                for iteration in T.Pipelined(rounds, num_stages=stages):
                    if mode == "contiguous":
                        index = T.int64(core) * rounds + iteration
                    else:
                        index = T.int64(iteration) * num_cores + core
                    if index < tasks:
                        apply(src, dst, xf, yf, index)
            else:
                stride = grid if mode == "balance" else num_cores
                for task in T.Persistent(
                    [tasks], stride, core, group_size=1, num_stages=stages
                ):
                    apply(src, dst, xf, yf, task)

    return fp4_bytes


VERSIONS = {
    "V1": (4096, 1, "base", False, 1),
    "V2": (4096, 1, "dual", False, 1),
    "V3": (16384, 4, "dual", True, 1),
}


for key, tile, stages in (
    ("t4s4", 4096, 4),
    ("t4s6", 4096, 6),
    ("t8s2", 8192, 2),
    ("t8s4", 8192, 4),
    ("t8s6", 8192, 6),
    ("t8s8", 8192, 8),
    ("t12s6", 12288, 6),
    ("t16s2", 16384, 2),
    ("t16s3", 16384, 3),
    ("t16s4", 16384, 4),
    ("t16s5", 16384, 5),
    ("t20s4", 20480, 4),
    ("t24s3", 24576, 3),
    ("t32s2", 32768, 2),
    ("t40s2", 40960, 2),
    ("s256", 256, 1),
    ("s512", 512, 2),
    ("s1", 1024, 1),
    ("s2", 1024, 2),
    ("s3", 1024, 3),
    ("s4", 2048, 2),
    ("s5", 4096, 2),
    ("s6", 2048, 1),
):
    VERSIONS[key] = (tile, stages, "mixed", True, 1)
for key in ("word16", "word32", "single", "mixed"):
    VERSIONS[key] = (16384, 4, key, True, 1)
VERSIONS["defaultL2"] = (16384, 4, "mixed", False, 1)
VERSIONS["unroll2"] = (16384, 4, "mixed", True, 2)
VERSIONS["unroll4"] = (16384, 4, "mixed", True, 4)


for mode in (
    "write",
    "alloc",
    "clean",
    "balance",
    "pipeline",
    "contiguous",
    "aligned",
    "reuse",
):
    VERSIONS[mode] = (16384, 4, "mixed", True, 1, mode)
for size in (2560, 3072, 4096, 5120, 6144, 8192):
    VERSIONS[f"d{size}"] = (size, 1, "mixed", True, 1, "direct")
VERSIONS["tinydefault"] = (4096, 1, "mixed", False, 1, "direct")
VERSIONS["t8normal"] = (8192, 6, "mixed", False, 1)
VERSIONS["t10s8"] = (10240, 8, "mixed", True, 1)


def get_kernel(name, unpack, pairs, cores):
    if name == "V4":
        name = "s2" if pairs <= cores * 4096 else "mixed"
    if name in ("V5", "other_tile", "other_cache", "other_depth"):
        if pairs <= cores * 1536:
            choices = ("d4096", "d5120", "tinydefault", "s5")
        elif pairs <= cores * 6144:
            choices = (
                "d6144",
                "d5120" if pairs <= cores * 5120 else "d8192",
                "s5",
                "s4",
            )
        elif unpack and pairs < 3 << 20:
            choices = ("t8s6", "t10s8", "t8normal", "t8s8")
        elif unpack and pairs <= 6 << 20:
            choices = ("t8normal", "n10", "t8s6", "defaultL2")
        elif unpack:
            choices = ("t10s8", "k13", "c10", "t16s5")
        elif pairs < 3 << 20:
            choices = ("k19", "t20s4", "w20", "mixed")
        elif pairs <= 24 << 20:
            choices = ("a10", "alloc", "w10", "t10s8")
        else:
            choices = ("t10s8", "t12s6", "c10", "t16s5")
        name = choices[("V5", "other_tile", "other_cache", "other_depth").index(name)]
    params = VERSIONS[name]
    if params[-1] == "direct" and pairs > params[0] * cores:
        raise ValueError("direct requires one wave")
    if name == "aligned" and pairs % params[0]:
        raise ValueError("aligned requires complete tiles")
    return candidate(unpack, cores, *params)


def build(name, unpack, x, out):
    from cann_ops_tilelang.config import get_num_vector_cores

    kernel = get_kernel(
        name, unpack, min(x.numel(), out.numel()), get_num_vector_cores()
    )
    ni, no = (1, 2) if unpack else (2, 1)
    return lambda x, out: kernel(x.view(-1, ni), out.view(-1, no))


# Probe smaller variations around the streaming and write-cache candidates.
for kib in (9, 11, 13, 14, 15, 18, 19):
    VERSIONS[f"k{kib}"] = (kib * 1024, min(8, 80 // kib), "mixed", True, 1)
for key, variant, cache, mode in (
    ("w10", "t10s8", True, "write"),
    ("w20", "t20s4", True, "write"),
    ("w12", "t12s6", True, "write"),
    ("w8", "t8s6", True, "write"),
    ("n10", "t10s8", False, "standard"),
    ("n12", "t12s6", False, "standard"),
    ("a10", "t10s8", True, "alloc"),
    ("c10", "t10s8", True, "clean"),
):
    VERSIONS[key] = (*VERSIONS[variant][:3], cache, 1, mode)
