# Tanh 算子精度实战（TileLang / Ascend）

把 `/home/y00936642/TanhCustom` 里的 AscendC tanh 算子移植成 TileLang，
并用它做一次**只看精度、不看性能**的实战：同一份公式在 fp16 / fp32 / 稳定式 / 硬件指令
四种路径下分别错在哪里，以及原始 `1e-3` 验收为什么挡不住这些错误。

## 目录

| 文件 | 说明 |
|---|---|
| `Tanh精度实战教程.md` | 主文档：AscendC 拆解、TileLang 移植、误差机制、golden 与验收、实测表 |
| `tanh_tilelang.py` | TileLang 算子，保留 `fp16` / `exp32` / `stable` / `intrinsic` 四种计算路径 |
| `test_tanh_accuracy.py` | 精度测试套件：fp64 真值、ULP 指标、分布覆盖、特殊值、padding、反向断言 |

## 环境

- Ascend NPU（实测 Ascend 950DT），CANN 9.3.0，`torch_npu` 可用；
- 已安装 tilelang（能 `import tilelang.ascend.language`）；
- 在**本目录下**运行，测试脚本直接 `from tanh_tilelang import tanh`。

## 快速开始

```bash
# 1) 原始算子的测试形态：[8,2048]、U(-3,3)，四条路径各跑一遍
python tanh_tilelang.py

# 2) 完整精度报告（约 1 分钟，含 5 次编译）
python test_tanh_accuracy.py
```

`test_tanh_accuracy.py` 会打印一张 case × mode 的表；末尾对正确实现做断言，
并对错误实现做“必须暴露问题”的反向断言。正常退出码为 0。

## 三条核心结论

1. `fp16` 直接算：`|x|>11.09` 时 exp 溢出为 NaN；近零处最大 3072 ULP，但仍能通过原始 1e-3 验收。
2. `exp32`（忠实移植）：`|x|>88.72` 时同样溢出；原始 `U(-3,3)` 分布完全覆盖不到。
3. `stable` / `intrinsic`：全范围无非有限值错误，`max_ulp <= 1`；`exp32` 与原 AscendC
   产物在原始输入上逐位一致，说明移植语义没有漂移。
