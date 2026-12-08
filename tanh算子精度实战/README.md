# Tanh 算子精度实战（TileLang / Ascend）

以 `/home/y00936642/TanhCustom` 里的 AscendC tanh 算子为原型，做成一份**只看精度、
不看性能**的课程样例。任务分两级：

- **基础篇**：2D 形状、bf16、手写 SIMD 显式指令（`T.SimdVF` + `T.simd.*`）；
- **进阶篇**：fp32，以及用 SIMT（`T.SimtVF` + `T.Parallel`）重写，可用硬件 `T.tanh`。

## 目录

| 文件 | 说明 |
|---|---|
| `Tanh精度实战教程.md` | 主文档：任务书、向量寄存器模型、代码逐段讲、精度坐标、golden/验收、实测表、练习 |
| `tanh_simd_2d.py` | 基础篇参考实现：2D、bf16、`exp` / `stable` 两条公式 |
| `tanh_advanced.py` | 进阶篇：fp32+SIMD、bf16/fp32 + SIMT |
| `test_tanh_accuracy.py` | 两篇共用的精度套件：fp64 真值、ULP、分布覆盖、特殊值、padding、反向断言 |

## 环境

- Ascend NPU（实测 Ascend 950DT），CANN 9.3.0，`torch_npu` 可用；
- 已安装 tilelang（能 `import tilelang.ascend.language`）；
- 在**本目录下**运行。

## 快速开始

```bash
# 1) 基础篇：原始测试形态 [8,2048]、U(-3,3)，两种公式各跑一遍
python tanh_simd_2d.py

# 2) 进阶篇：fp32 与 SIMT 的几条路径
python tanh_advanced.py

# 3) 完整精度报告（8 条实现 × 7 种分布，约 2 分钟）
python test_tanh_accuracy.py
```

`test_tanh_accuracy.py` 会打印 case × variant 的表；末尾对正确实现做正向断言，
对错误实现做“必须暴露问题”的反向断言。正常退出码为 0。

## 核心结论

1. **bf16 输出的 exp 公式在定义域内是精确的**（`U(-3,3)` 上 0 ULP），
   但 `|x| > 88.72` 会 `inf/inf = NaN`，且 `tanh(±Inf)` 也错。
2. **fp32 输出会暴露同一个公式的误差**：常规分布上 4908~16315 ULP；
   硬件 `T.tanh` 只有 2 ULP。原始的 `1e-3` 阈值对两者全部放行。
3. **近零处所有 exp/stable 实现都有抵消**：绝对误差 ~1e-7，bf16 ULP 可达上万；
   硬件 tanh 为 0 ULP（bf16）/ 1~2 ULP（fp32）。
4. **验收阈值必须跟 dtype 绑定**：`1e-3` 在 bf16 上小于半个 ULP（会误伤正确实现），
   在 fp32 上约等于 1.7e4 ULP（什么错都放行）。
