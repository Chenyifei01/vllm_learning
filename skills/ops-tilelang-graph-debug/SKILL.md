---
name: ops-tilelang-graph-debug
description: 排查 Ascend TileLang 算子的 torch.compile 断图、npugraph_ex 捕获失败、ACL Graph 重放错误、换址重捕获、配置缓存未刷新、eager 回退以及单测通过但组测或 CI 失败。用于故障定位和复测，首次接入按当前仓的 ops-tilelang-torch-compile 执行。
---

# 图模式故障排查

先读目标算子工作仓及其上级目录中适用的 `AGENTS.md`，在目标工作仓核对该分支已有的 `.agents/skills/ops-tilelang-operator/SKILL.md`、`.agents/skills/ops-tilelang-torch-compile/SKILL.md` 和当前测试 helper。用户仅要求排查时保持只读。`ops-tilelang` 工作仓遵守[增量 CI](../ops-tilelang-incremental-ci/SKILL.md)，涉及 CI 时先核对实际检出的合并提交，区分未执行、取消、超时、设备启动和测试失败。

## 找到第一次失败

记录提交、真实导入路径、软件版本、执行目标、完整 pytest node ID、测试级别、seed、worker、日志中首个用户栈帧和异常。分别记录 TileLang 代码生成目标 `auto` / `pto` 和 `torch.compile` 后端 `npugraph_ex`。保留失败进程原始日志，优先看首个异常。捕获失败后另起进程验证，后续的 `Offset increment outside graph capture` 可能是次生错误。

| 首次异常或现象 | 最小对照与下一步 |
|---|---|
| 导入或注册失败 | 新进程只导入当前工作仓的包，查重复注册、导出身份、装饰器顺序、schema、可选输出和 `mutates_args`。避免从两个源码路径同时导入同名 op。 |
| eager 已错或 fake 不符 | 用同一合法输入对照独立 Golden、公开入口与实际实现。对注册对象跑 `torch.library.opcheck(op, args, test_utils=('test_schema', 'test_faketensor'))`。核对 shape、dtype、stride、offset、返回结构、别名与写入。fake 只用元信息。检查 dispatcher 是否提前改写了待校验的输入。 |
| Dynamo Unsupported、graph break、guard 失败 | 分别最小化公开 op 和外层组合，保留触发问题的标量、view 和执行上下文。用 `torch.compile(..., backend='eager', fullgraph=True, dynamic=False)` 缩小追踪问题，必要时在独立进程启用 `TORCH_LOGS=graph_breaks,recompiles`。此对照不证明 ACL Graph 已运行。 |
| JIT、launch 或 capture_begin 失败 | 用相同目标和配置单独跑 eager，检查编译产物和首次编译路径。查真实执行中的主机同步、设备回读、值依赖分支、流和 generator 状态，区分编译失败与设备捕获失败。不能靠包一层 custom_op 消除捕获限制。 |
| 值正确但没有重放，或每轮都捕获 | 核对编译禁用、强制 eager、后端捕获上限、guard、静态标量、换址、持有前次输出、配置刷新。分开记录 Dynamo 重编译、TileLang JIT 工厂调用和 ACL Graph 事件，三者不一一对应。 |
| 重放数值错或原地写错位置 | 每轮重算 Golden，查是否仍绑定旧地址、读了旧输入、别名被破坏、状态重复更新或尾块没覆盖。原地算子用独立副本模拟整个序列，比较完整底层存储、未写区域和只读输入。 |

## 验证同一张图的行为

1. 用当前仓 helper 构造一次 compiled 对象。固定形状路径通常为 `torch.compile(public_op, backend='npugraph_ex', fullgraph=True, dynamic=False)`。保留调用方的梯度和 inference 语义。先验证非空单算子，再测组合图。空输入单列契约检查，可能无设备工作。
2. 在同一对象上依次运行首次调用、原地址换有效数据、同元信息换地址并换数据。保留旧输入直到确认非空新输入指针不同。保持 shape、dtype、device、stride、storage offset、别名、requires_grad、is_inference 和特化标量一致。动态形状另检 guard 和预期重新特化。
3. 逐轮在图外准备输入、参考和状态。用 CPU profiler 单独包住每次 compiled 调用和设备同步，核对当前后端事件名。输出在下一轮前校验，用完释放容器及解包引用，必要时在图外复制快照。保留应跨轮演进的状态。首次捕获和重放可以同时发生。
4. 同址换值应按契约复用。对支持地址替换的纯函数，换址也应重放且不重捕获。写入状态换址可能合法重捕获，核实实际写入新状态。不能删 mutation 声明或只看组合图汇总。仅有 `fullgraph=True`、正确数值或 profiler 总数都不足以证明复用。
5. 核数或配置相关故障复用同一 compiled 对象，检查默认→覆盖→重复同值→恢复→非法值，以及环境变量增改删后配置 API 的刷新。对照输出、实际工厂参数、内核对象和图事件。切换期间不手动 reset 或重建对象。查外层图失效和内层 JIT 键是否分别覆盖真实依赖。

## 核验事件

优先读取已有日志。需实机复测时在已加载环境的仓根运行，设备由调用方指定。以下示例适用于当前仓有对应 FP4 用例、pytest-xdist 和 `tests/testing/quant.py` 日志的分支。按实际故障替换用例和预期。串行运行便于区分单个调用，复现前序污染时把前序 node 放在同一 pytest 命令中。

```bash
(
    set -eu
    run=$(mktemp -d)
    printf '日志目录 %s\n' "$run"
    case_id='tests/quant/test_quant_fp4_pack.py::test_quant_fp4_pack_graph'
    standalone="${case_id}[four-slot-tail]"
    composed="${case_id}[shape0-0]"
    checker="${OPS_TILELANG_SKILLS_DIR:-${CODEX_HOME:-$HOME/.codex}/skills}/ops-tilelang-graph-debug/scripts/check_replay.py"
    export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
    status=0
    for target in auto pto; do
        log="$run/$target.log"
        printf 'HEAD=%s TILELANG_DEFAULT_TARGET=%s\n' "$(git rev-parse HEAD)" "$target" >"$log"
        rc=0
        TILELANG_DEFAULT_TARGET="$target" python -B -m pytest -n 0 -vv --color=no \
            --log-cli-level=INFO -m 'not benchmark' "$standalone" "$composed" >>"$log" 2>&1 || rc=$?
        printf '%s pytest rc=%s\n' "$target" "$rc"
        if [ "$rc" -ne 0 ]; then
            status=1
            continue
        fi
        for node in "$standalone" "$composed"; do
            python3 "$checker" "$log" --node "$node" --expect capture reuse reuse || status=1
        done
    done
    exit "$status"
)
```

- 脚本只读单次串行 pytest 日志中指定 node 的 `live log call`，需要 `NPU graph events:` 逐次记录和通过标记。遇到首个失败先读原始栈，脚本判定不代替 pytest 退出码或整组结果。xdist 交错日志、日志缺失或不支持的事件名需单独取证。
- 其他 helper 可在仓外保存一次序列的 JSON 数组，元素为三项非负整数计数 `acl_graph_capture`、`acl_graph_replay`、`fx_run_eagerly`，省略 `--node`。先按用例约定每轮预期。`capture` 要求有捕获，`capture-replay` 要求两者均有，`reuse` 要求有重放且无捕获，`replay` 允许同时捕获。脚本适用于从已知捕获开始、每轮都不允许 eager 的序列。真实预热单列，不能把意外回退解释成预热。
- 返回码 0 仅表示逐轮计数符合预期，1 表示回退或预期不符，2 表示输入、用例状态或证据不完整。不得为了通过而放宽预期。缺事件时先核实当前 torch_npu 版本的 profiler 标记、后端日志或计数器。

## 单测通过、组测失败

- 先新进程单跑，再按原 worker 的先后顺序在同一进程跑前序用例和失败用例。每次用新进程缩小前序集合，保留触发顺序、参数 ID 和 seed。对照默认设备上下文、fixture 清理、环境配置、编译缓存、generator、梯度模式和残留引用。找出状态变化后优先修正其来源。
- FP4 的历史例子中，前序测试显式设置 CPU 默认设备，PyTorch 2.10 的 `Tensor.unflatten` 在追踪 `super().unflatten()` 时失败。用纯张量表达式替换 Pack 后，CPU 的 Dynamo 对照也能复现。改用等价的 `torch.unflatten` 后再测组合图和单算子。仅在隔离测试中复现全局状态，不把切卡动作写入算子。
- inference 捕获影响训练图时，查本仓 `tests/optim/test_loss_scale.py` 和 `tests/quant/test_quant_fp4_pack.py` 中的 generator 隔离。确有证据时，在测试 fixture 中先查询当前设备，保存 graphsafe 状态，临时换用克隆，退出时在 `finally` 中清理测试图并恢复原状态。普通随机种子不能代替状态恢复。无须 autograd 的显式前后向可核对 inference 上下文是否一致，求导参考和训练必须保留真实梯度语义。

结果写明首错、最小触发条件、每轮数值与事件、配置与状态证据，区分已复现、仅推测和未测项。修复后先复跑原失败序列，再按影响范围覆盖独立进程、同进程及两个代码生成目标。未获授权不推送或触发门禁。
