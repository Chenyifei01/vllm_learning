# Ascend 950 单核 FP32 Add 实验

[vf_probe.h](vf_probe.h) 使用一个 AIV。每条链读入 64 个 FP32 元素，在寄存器内逐轮加 1，最后写回全部活动元素。输入与输出分别预留 512 个 FP32 元素。链数只能取 1 或 8，[主机代码](driver.h)限制轮数为 3 到 65535，确保能检测直接合并循环的情况。

## 读数的含义

- 固定链数，改变轮数，检查计时与轮数是否近似线性。设每轮增加的时间为 s 微秒。单链的 s 表示依赖链每步的有效成本，八链的 512 / s 表示并行链每微秒处理的元素数。
- 八链仍存在各自的跨轮依赖。循环控制、编译器调度和未隐藏的延迟都可能影响结果。只在同一构建和时钟状态下比较斜率，不能将它们直接认作硬件峰值或单指令周期。
- 每次构建核对生成的设备指令。确认循环中保留对应数量的向量 Add、没有逐轮 UB 读写和寄存器溢出。若启用了允许浮点重排的编译选项，先复核舍入行为。可用一个大数通道辅助检出加法折叠。在最近舍入下，FP32 的 33554432 连续加 1 保持不变，直接加上 3 则会改变值。其余通道应使用彼此不同、累加后仍精确的小整数。

## 接口依据

- [RegTensor](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/reg_vector_compute/register_data_types/RegTensor.md) 与 [VF 循环要求](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/reg_vector_compute/key_features/key_feature_description.md)说明寄存器长度与循环计数类型。
- [Add](https://asc.gitcode.com/api/SIMD-API/basic_api/reg_vector_compute/basic_arithmetic/Add.html) 和 [Duplicate](https://asc.gitcode.com/api/SIMD-API/basic_api/reg_vector_compute/data_padding/Duplicate.html)提供 950PR、950DT 的寄存器操作。
- [VF 调用与队列](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/reg_vector_compute/vf_call/asc_vf_call.md)和 [AIV 启动示例](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_10052.html)说明调用边界及核类型。
