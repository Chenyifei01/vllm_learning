# T.device_assert 运行结果（用于截图）

代码：`../code/device_assert_demo.py`

```python
T.device_assert(
    (idx >= 0) & (idx < n),
    msg="index_out_of_range",
    no_stack_info=True,
)
```

## 复现

```bash
cd /home/y00936642/ops-tilelang
python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/assets/code/device_assert_demo.py --case pass
python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/assets/code/device_assert_demo.py --case fail
```

- `--case pass`：`n=8, idx=5`，断言通过；
- `--case fail`：`n=8, idx=100`，断言失败，进程被 abort。

## pass 输出（关键行）

```text
[demo] case=pass n=8 idx=5 before launch
[demo] kernel returned: y=5.0
```

## fail 输出（关键行）

```text
[demo] case=fail n=8 idx=100 before launch
[AIV Block 0/1] Device assert failed: index_out_of_range BlockIdx=0
[AIV Block 0/1] [ASSERT] .../debug.h:284: void __asc_aicore::device_assert_fail_with_msg(const __gm__ char *): Assertion 'false' failed.
...
RuntimeError: npuSynchronizeDevice:../torch_npu/csrc/core/npu/NPUStream.cpp:565 NPU function error: device error type 3, error code is 507035
[ERROR] ... ERR00100 PTA call acl api failed
```

完整输出见 `device_assert_pass.log` 与 `device_assert_fail.log`。

## 截图建议

- 截 fail 的前两行（`Device assert failed: index_out_of_range` +
  `[ASSERT]`）和最后的 `RuntimeError ... error code is 507035`；
- 如果要并排对比，pass/fail 各截一张，标上 `idx=5` 和 `idx=100`；
- 注意：断言失败会 abort 整个进程，pass/fail 必须分开运行，不能放在同一次
  Python 进程里。

## 说明

- `msg` 非空时编译期会提示 `Non-empty msg may slightly slow down the kernel`；
  这是预期警告，demo 为了可读性保留了 message。
- `no_stack_info=True` 不收集栈信息，开销更小；调试阶段可以去掉它来保留栈。
- 没有 NPU toolkit 的主机 trace 会把 assert 编译成 no-op；真实设备上才会触发。
