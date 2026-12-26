# 两个 FP4 编码怎样装进一个字节？从位运算到 Ascend 950 的四槽流水

假设 KV 缓存已经量化完，前四个字节是 `A3 B5 00 08`。如果每个字节只有低四位存放有效编码，写入缓存时只需要保留 **`53 80`**。为什么输入里 `3` 排在 `5` 前面，合并后却写成 `53`？为什么最后一个字节的最高位不能丢？

这两个问题决定了 `quant_fp4_pack` 的算法。把同样的操作扩展到 `8192 × 8192` 个编码时，怎样让向量核连续读写，同时把相邻字节送到正确的计算位置？

本文沿着 [ops-tilelang PR #188](https://gitcode.com/cann/ops-tilelang/pull/188) 的 `7a81b7b` 版本，从一对字节写到一个向量核，再看 56 个核的执行过程。范围仅限打包。量化、缩放因子和后续如何读取缓存都由上下游处理。

## 1. 先把一对字节算对

输入的每个 `uint8` 容纳一个四位编码。沿最后一维，从下标 0 开始，每两个相邻元素组成一对。**偶数位置占输出的低四位，奇数位置占高四位。** 按通常的二进制书写顺序，高位在左，所以图中第二个编码出现在左边。

```text
输入下标       0              1
输入字节      0xA3           0xB5
二进制      1010 0011      1011 0101
有效编码         0011           0101

偶数位置     0000 0011     x[0] & 0x0F
奇数位置     0101 0000     (x[1] & 0x0F) << 4
按位合并     0101 0011     0x53
```

再看第二对 `00 08`。如果采用 FP4 E2M1 编码，`0x0` 和 `0x8` 分别表示正零和负零。两者在浮点比较中相等，位模式却不同。打包后必须得到 `0x80`。因此，检验打包结果要**逐字节比较**，浮点容差会漏掉这类错误。

下面这段代码可以直接在 CPU 上运行。切片和位运算与仓内的[参考实现](https://gitcode.com/Will_09/ops-tilelang/blob/7a81b7b1c63947b45b56ba4bed10ce3e8f1d5493/tests/quant/quant_fp4_pack_ref.py)一致。

```python
import torch


def pack_ref(x):
    even = x[..., ::2] & 0x0F
    odd = x[..., 1::2] & 0x0F
    return even | (odd << 4)


x = torch.tensor([[0xA3, 0xB5, 0x00, 0x08]], dtype=torch.uint8)
y = pack_ref(x)
assert y.tolist() == [[0x53, 0x80]]
assert torch.equal(y & 0x0F, x[..., ::2] & 0x0F)
assert torch.equal(y >> 4, x[..., 1::2] & 0x0F)
```

最后两个断言分别检查了输出的两个半字节。由此也能看出，这个变换完整保留的是低四位编码。原始字节中的 `A` 和 `B` 已经丢弃。64 MiB 的这种编码数组可以缩到 32 MiB，缩放因子等元数据的大小不会跟着减半。由于每对只读写一次，处理 N 个编码的时间复杂度为 O(N)，输出占 N/2 字节。

## 2. 为什么可以把多维张量摊平

[公开接口](https://gitcode.com/Will_09/ops-tilelang/blob/7a81b7b1c63947b45b56ba4bed10ce3e8f1d5493/src/cann_ops_tilelang/quant/quant_fp4_pack.py)是 `y = quant_fp4_pack(x)`，输入形状为 `[..., K]`，返回独立的 `uint8` 张量 `[..., K // 2]`。

- 调用方事先选定设备，输入采用 **ND 物理存储格式**。算子不切卡，也不查询或转换物理格式。
- 输入至少一维，类型为 `torch.uint8`，采用连续的 `torch.strided` 布局。允许非零存储偏移，拒绝带惰性取负标记的视图。
- 最后一维 `K` 必须是偶数。合法空输入直接返回空输出，跳过内核发射。`[0, 4]` 合法，`[0, 3]` 仍会报错。

在已安装算子并选好 NPU 的环境中，可以接着上一节的例子核对设备结果。

```python
import torch_npu
from cann_ops_tilelang import quant_fp4_pack

packed = quant_fp4_pack(x.npu())
assert torch.equal(packed.cpu(), y)
```

为什么不能只判断元素总数为偶数？把形状 `[2, 3]` 的输入直接摊平，第二对就会跨行。

```text
第 0 行       a  b  c
第 1 行       d  e  f
摊平后分组   (a, b) (c, d) (e, f)
                     ↑ 跨过了行边界
```

当 `K` 为偶数时，每行的起点 `row × K` 和终点 `(row + 1) × K` 都落在编码对的边界上。于是可以把所有前导维度合在一起，令 `P = x.numel() // 2`，只需两个视图就能描述整个计算。

```python
pairs = out.numel()
src = x.view(pairs, 2)
dst = out.view(pairs, 1)
```

这里的 `out` 已经按输出形状用 `torch.empty` 分配好。`view` 只改变索引方式，输入没有被复制。第 `p` 对的两个输入字节位于偏移 `2p` 和 `2p + 1`，输出字节位于偏移 `p`。

```text
out[p] = (x[2p] & 0x0F) | ((x[2p + 1] & 0x0F) << 4)
```

**下文的 tile 大小、块起点和尾块长度都以编码对为单位**，每对读 2 字节、写 1 字节。

PyTorch 编图和 TileLang 编译分别使用了这层简化。公开函数直接注册为 `torch.library.custom_op`，其 fake 实现复用同一套元数据校验和输出形状推导，编图时无需读取真实编码。TileLang 将 `pairs` 声明为动态长度，核数、块长和槽数作为编译参数。同一调度配置可以处理多个长度，而固定形状的 PyTorch 图重放仍需保持形状和步长等元数据一致。

## 3. 一次连续加载怎样得到奇偶两组编码

参考实现的两个切片在逻辑上都跨着一个字节取数。若先把奇偶两组各写成一个全局内存张量，再分别做掩码和移位，数据就要多次离开计算单元。TileLang 实现把分组放到向量加载这一步完成。

先由 MTE2 把一段连续输入从全局内存（GM）搬到每核的片上缓冲区（UB）。随后，向量指令 `S.vld2` 以 `DINTLV_B8` 模式读取相邻字节，按下标奇偶拆成两组寄存器。以 8 个字节示意，实际每组处理 256 对。

```text
UB 输入      a0 b0 a1 b1 a2 b2 a3 b3
                     │ vld2
even         a0    a1    a2    a3
odd          b0    b1    b2    b3
              ↓     ↓     ↓     ↓
UB 输出    [b0|a0][b1|a1][b2|a2][b3|a3]
```

方括号内左半是高四位，右半是低四位。上下对应的向量位置称为一条 lane，每条 lane 独立产生一个输出字节。下面把[内核的 `pack` 宏](https://gitcode.com/Will_09/ops-tilelang/blob/7a81b7b1c63947b45b56ba4bed10ce3e8f1d5493/src/cann_ops_tilelang/quant/quant_fp4_pack_kernel.py#L37)拆开写，便于对照图中的每一步。

```python
with T.SimdVF():
    mask = S.vdup(T.uint8(15), T.uint8)
    for group in T.serial(tile // 256):
        i = group * 256
        even, odd = S.vld2(src[2 * i], dist='DINTLV_B8')
        lo = S.vand(even, mask)
        hi = S.vshls(odd, 4)
        S.vsts(dst[i], S.vor(lo, hi), dist='NORM_B8')
```

这里比参考实现少做了一次按位与。对 `uint8` 的每条 lane，`0xB5 << 4` 在保留 8 位后就是 `0x50`，原来的高四位已经移出。偶数位置的掩码却不能去掉，否则 `0xA3 | 0x50` 会得到错误的 `0xF3`。如果把这段逻辑移植到更宽的整数类型，还要明确结果截断到 8 位的位置。

每轮向量循环消耗 512 字节，生成 256 字节。一个 19,456 对的完整块要执行 76 轮。中间的奇偶向量、掩码和移位结果都留在核内，MTE3 只把合并后的字节写回 GM。

## 4. 从一块数据到 56 个向量核

假设有 `C` 个可用向量核。块越大，每次搬运越长，但可同时分给不同核的块也越少。比如输入 `256 × 1024` 只有 131,072 对，若一律采用 19,456 对的大块，只能分出 7 块。改用 6,144 对后可以分出 22 块。

这就是 [`select_schedule`](https://gitcode.com/Will_09/ops-tilelang/blob/7a81b7b1c63947b45b56ba4bed10ce3e8f1d5493/src/cann_ops_tilelang/quant/quant_fp4_pack_kernel.py#L12) 同时按总对数和核数分档的原因。代码从上到下选择第一条满足的规则。表中容量只算输入和输出缓冲。

| 总对数 P 的上界 | 每块编码对数 | 每核槽数 | 每核 UB 用量 |
|---|---:|---:|---:|
| 1,536 × C | 4,096 | 1 | 12 KiB |
| 6,144 × C | 6,144 | 1 | 18 KiB |
| 12,288 × C | 12,288 | 1 | 36 KiB |
| 16,384 × C | 16,384 | 1 | 48 KiB |
| 超过上述范围 | 19,456 | 4 | 228 KiB |

块数为 `ceil(P / tile)`，发射的核数取块数和 `C` 中较小的一个。前四档保证每核最多处理一块，单槽足够。超过 `16,384 × C` 就进入四槽路径，即使换成 19,456 的块长后恰好只需一轮。这个边界来自调度策略，不能简单写成“第二轮才启用四槽”。

以 `8192 × 8192` 为例，输入共有 33,554,432 对。按大块划分，得到 1,724 个整块和一个含 12,288 对的尾块。1,725 块分给 56 个核，前 30 轮每轮都能占满 56 个核，最后一轮还有 45 块。

## 5. 为什么四槽能让搬入和写回重叠

同一块数据必须先读、再算、最后写。若只有一套输入和输出缓冲，下一次搬入需要等向量单元读完上一次的输入，下一次计算也要等写回单元用完上一次的输出。增加缓冲版本后，三个单元就可以同时处理不同块。

| 执行单元 | 对一个整块做的事 | 复用同一槽之前必须满足的条件 |
|---|---|---|
| MTE2 | 从 GM 读入 38 KiB，放进输入槽 | VECTOR 已读完这个槽的上一份输入 |
| VECTOR | 做 76 轮奇偶分离和按位合并 | 本块已搬入，MTE3 已释放上一份输出占用的槽 |
| MTE3 | 从输出槽写回 19 KiB 到 GM | VECTOR 已算完本块的有效输出 |

每个槽位配一块输入区和一块输出区，合计 `38 + 19 = 57 KiB`。四槽共用 `4 × 57 = 228 KiB`，满足内核设置的 240 KiB 预算。相同块长再增加一个槽需要 285 KiB。这里的“四”指缓冲区的版本数，读、算、写三个单元都能使用这些版本。

在 TileLang 中，`T.annotate_buffer_versions` 声明输入和输出各有几个版本，`T.Persistent` 让一个核循环领取多块数据。下面截取大输入的路径，`tasks` 为总块数。

```python
src = T.alloc_shared((tile * 2,), T.uint8)
dst = T.alloc_shared((tile,), T.uint8)
T.annotate_buffer_versions({src: stages, dst: stages})
for task in T.Persistent([tasks], num_cores, core, group_size=1, num_stages=stages):
    process(xf, yf, src, dst, task)
```

区分**全局块号**和**核内轮次**很重要。以 56 核为例，在这份实现生成的代码中，第 `w` 轮里，核 `c` 处理全局块 `56 × w + c`，超出总块数就跳过。槽号按这个核自己的轮次循环。

| 核 0 的轮次 w | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| 全局块号 | 0 | 56 | 112 | 168 | 224 |
| 槽号 | 0 | 1 | 2 | 3 | 0 |

如果误用全局块号对 4 取余，表里五个块就都会落到槽 0。编译器生成的代码用核内版本计数器选择槽位，并在需要复用时等待相应事件。输入槽一旦被 VECTOR 读完就能重新搬入，即使对应的输出还在写回。这也是分开管理输入和输出缓冲的好处。

## 6. 第五轮只剩一对，为什么不用清空 UB

[图重放测试](https://gitcode.com/Will_09/ops-tilelang/blob/7a81b7b1c63947b45b56ba4bed10ce3e8f1d5493/tests/quant/test_quant_fp4_pack.py#L268) 里有一个看起来很奇怪的形状 `(1, 8716290)`。把最后一维除以二，就能看出它是怎样选出来的。

```text
8,716,290 ÷ 2 = 4,358,145 对
              = 4 × 56 × 19,456 + 1 对
```

前 224 块刚好让每个核用完四个槽。第 225 块的全局编号为 224，又回到核 0 的槽 0。此时槽里可能还留有上次的内容，而新输入只剩 **2 字节**。

看一次 `process` 的关键操作。全局偏移先提升到 `int64` 再相乘，只有块内有效长度 `size` 缩回 `int32`。

```python
pos = T.int64(task) * tile
size = T.cast(T.min(tile, pairs - pos), T.int32)
end = pos + size
src_start, src_end = 2 * pos, 2 * end
T.copy(xf[src_start:src_end], src[: 2 * size], l2_cache_ctrl='NOTALLOC_KEEP')
pack(src, dst)
T.copy(dst[:size], yf[pos:end], l2_cache_ctrl='NOTALLOC_CI')
```

最后一块的 `pos = 4,358,144`，`size = 1`。MTE2 只读入 `xf[8716288:8716290]`。向量循环仍按整块执行，但第一个输出字节只依赖刚搬进来的两个字节。其余 lane 没有机会改变它，MTE3 也只把 `dst[0]` 写进 `yf[4358144]`。

这段尾块处理依靠两个条件同时成立。**有效结果只依赖有效输入，写回范围又恰好等于有效输出。** 换成块内求和或最大值，其他 lane 就可能参与结果，不能直接沿用这套处理方式。

测试还让输入从底层存储偏移 257 字节开始，并在图重放时更换输入地址。这样一次就能检查槽位复用、极短尾块以及重放是否仍在读旧地址。

## 7. 对着流水图找一次真正的重叠

![8192 × 8192 的 FP4 Pack 在 core5.veccore0 上的完整流水和 14–20 µs 局部放大](https://raw.githubusercontent.com/Chenyifei01/vllm_learning/10927ea7aac308e9b9e034057565806c2b4c2318/quant_fp4_pack/trace.png)

[查看原图](https://github.com/Chenyifei01/vllm_learning/blob/10927ea7aac308e9b9e034057565806c2b4c2318/quant_fp4_pack/trace.png) · [原始流水事件](trace.json) · [优化开发记录](optimization.md)

这张图来自早期版本 `cd8695b` 的 Pack 路径，使用 `msopprof PipeTimeline` 采集。该形状与本文代码同样使用 56 个向量核、每块 19,456 对和四槽缓冲。上半图展示一个采样核，下半图放大同一核的 14–20 µs。读图时可以沿着 **16.75 µs** 画一条竖线。

| 轨道 | 这条竖线穿过的可见区间 | 正在做的工作 |
|---|---|---|
| 绿色 MTE2 | 0.721–33.196 µs | 连续搬入输入 |
| 紫色 VECTOR | 16.730–16.849 µs | 合并奇偶编码 |
| 橙色 MTE3 | 16.710–17.074 µs | 写回已完成的输出 |

这段紫色计算完整落在橙色写回区间内，绿色搬入也一直在进行。三个单元可以同时工作。图中没有标注块号，无法从颜色反推出每个事件对应哪一块。采样也可能把连续忙时合成一个长区间，因此长绿条不代表只发起了一次搬运。

用查看器打开同目录的 `trace.json`，选中 `core5.veccore0` 即可找到图中这段流水。文件中 `ts` 和 `dur` 的单位均为微秒。静态图选了可见活动跨度最接近 12 个采样核中位数的核。

再看全部 12 个采样核。对每个核先合并搬入和写回的时间区间，再与该核的向量忙时求交集，最后跨核累加。这样同时读写的时间只算一次。

```text
向量计算与任一搬运重叠的时间 / 向量忙时
= 40.748 µs / 42.147 µs
≈ 96.7%
```

分母只包括向量单元工作的时候。这个比例回答的是“计算时有多少时间也在搬数据”。它无法说明整次任务用了多少带宽。后一个问题需要独立计时。

## 8. 为什么向量单元只忙了约 11%

下面是 [PR #188](https://gitcode.com/cann/ops-tilelang/pull/188) 的打包数据，采集版本为 `5676e91`。在 Ascend 950DT 上用 `msopprof` 预热 5 次，每个形状轮换 20 组输入，取 20 次设备任务时延的中位数。下表沿用这一批历史测量，未对文章所读的 `7a81b7b` 重新计时。

| 输入形状 | 每块对数 × 槽数 | 活跃向量核 | 打包时延 | 逻辑有效带宽 | MTE2 活跃占比 |
|---|---:|---:|---:|---:|---:|
| 256 × 1024 | 6,144 × 1 | 22 | 1.9635 µs | 0.2003 TB/s | 39.77% |
| 1024 × 1024 | 12,288 × 1 | 43 | 2.3230 µs | 0.6771 TB/s | 46.12% |
| 1024 × 1536 | 16,384 × 1 | 48 | 2.6110 µs | 0.9036 TB/s | 50.14% |
| 8192 × 8192 | 19,456 × 4 | 56 | 34.9215 µs | 2.8826 TB/s | 97.53% |

大输入每次读 64 MiB，写 32 MiB。把两者相加，再除以设备时延，就得到了逻辑有效带宽。

```text
读写字节数 = 8192 × 8192 × (1 + 1/2) = 100,663,296 B
有效带宽   = 100,663,296 B ÷ 34.9215 µs ≈ 2.8826 TB/s
带宽占比   = 2.8826 ÷ 4 ≈ 72.06%
```

这里用 4 TB/s 作对照，按十进制计算 TB/s。逻辑读写量没有计入缓存和协议产生的额外流量。在同一批测试中，PyTorch NPU 的切片、掩码、乘 16 和按位或共发射 6 个设备任务，逐次合计后取中位数为 270.7790 µs。TileLang 将它们合在一个设备任务里，时延比为 **7.75×**。这个对照排除了 Python 调度、内存分配和任务间等待，不能直接换算成模型加速比。

同形状的 `PipeUtilization` 显示，MTE2、VECTOR、MTE3 的活跃占比分别为 **97.53%、10.85%、20.83%**。每次采集先按各核的 `aiv_total_cycles` 加权，再取 20 次的中位数。各单元可以并行，三个数不能相加。MTE2 活跃也不等于 HBM 每个周期都跑满了带宽。

回到最初的位运算。每一对都要搬 3 字节，向量单元只做分离、按位与、左移和按位或。读入持续忙碌，而大部分向量工作已经与搬运重叠。此时即使再省一条向量指令，搬入这 64 MiB 的工作量也没有变。

若目标是达到 4 TB/s 的 80%，同样的 96 MiB 需要在 **31.4573 µs** 内处理完，比实测还要省约 3.46 µs。一个值得验证的方向是让上游量化内核直接写出打包字节。如果展开的编码没有其他消费者，就能省去一次 64 MiB 的中间写出和一次 64 MiB 的重新读入。省掉的 128 MiB 是跨两个算子计算的逻辑流量，实际收益仍要在融合后实测。

## 9. 怎样验证自己的改动

在已配置 Ascend 环境的 `ops-tilelang` 仓库根目录，运行以下命令。第一条检查默认后端，第二条检查 PTO。

```bash
OPS_TILELANG_TEST_LEVEL=2 TILELANG_DEFAULT_TARGET=auto \
    python -m pytest tests/quant/test_quant_fp4_pack.py -m 'not benchmark'
OPS_TILELANG_TEST_LEVEL=2 TILELANG_DEFAULT_TARGET=pto \
    python -m pytest tests/quant/test_quant_fp4_pack.py -m 'not benchmark'
```

建议按改动的位置选择最容易暴露问题的用例。

| 改动 | 先看哪个测试 | 它能发现什么 |
|---|---|---|
| 奇偶分离、掩码、移位 | `test_quant_fp4_pack_exhaustive` | 穷举 256 × 256 种字节对，检查高位污染和位序颠倒 |
| 分档和块长 | `test_quant_fp4_pack_tile_switch`、`test_quant_fp4_pack_tail_guards` | 检查阈值及块边界前后一对，覆盖非零存储偏移 |
| 流水槽数、输入地址 | `test_quant_fp4_pack_graph[four-slot-tail]` | 检查第五轮复用、单对尾块和换址重放 |
| GM 偏移计算 | `test_quant_fp4_pack_large_offsets` | 让写偏移跨过 2³¹ 字节、读偏移跨过 2³² 字节，需要足够空闲显存 |

要重新采集大输入的流水，先安装打包算子并由调用环境选好设备。下列命令在临时目录中创建采集脚本，保留本文随附的原始数据。参考结果在 CPU 上生成，采集的第一条设备内核就是打包算子。

```bash
run=$(mktemp -d)
cat > "$run/pack.py" <<'PYTHON'
import torch
import torch_npu
from cann_ops_tilelang import quant_fp4_pack

torch.manual_seed(1037)
src = torch.randint(256, (8192, 8192), dtype=torch.uint8)
expected = src[:, ::2] % 16 + (src[:, 1::2] % 16) * 16
x = src.npu()
torch.npu.synchronize()
out = quant_fp4_pack(x)
torch.npu.synchronize()
assert torch.equal(out.cpu(), expected)
assert torch.equal(x.cpu(), src)
print('Verified pack')
PYTHON

TASK_QUEUE_ENABLE=0 msopprof --aic-metrics=PipeTimeline --warm-up=5 \
    --launch-count=1 --replay-mode=kernel --output="$run/profile" \
    python -Bu "$run/pack.py"
find "$run/profile" -name trace.json
```

确认脚本打印 `Verified pack` 后，把生成的 `trace.json` 导入支持 Chrome Trace Event 的查看器。先找同一核上搬入、计算和写回都活跃的时段，再回到独立计时检查总时延。前者解释流水如何运行，后者才回答改动有没有让算子更快。
