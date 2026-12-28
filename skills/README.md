# Ops-TileLang 算子开发技能

这里收录 6 个用于 Ascend 算子开发的 Agent 技能。每个目录的 `SKILL.md` 说明适用条件、操作步骤和如何判断结果，`agents/openai.yaml` 提供调用示例。除送审检视外，其余五项都附有可单独运行的 Python 脚本。

## 按任务选择

| 要解决的问题 | 技能 | 可以直接交给 Agent 的任务 |
|---|---|---|
| 分块不均、流水有空泡 | [性能调优](ops-tilelang-performance-tuning/SKILL.md) | 比较两组 tile 和槽数的 UB 用量、最重核负载与首次复用边界，列出需要实测的形状。 |
| 编译断图、单测过而组测失败 | [图模式排查](ops-tilelang-graph-debug/SKILL.md) | 找到首个异常，逐次核实捕获、同址换值、换址重放和 eager 回退。 |
| 选择用于 PR 的 `trace.json` | [流水采集与筛选](ops-tilelang-pipeline-trace/SKILL.md) | 核对任务身份、缺轨与截断，选出有代表性的完整原始流水，说明采样范围。 |
| 复核时延、带宽和加速比 | [msopprof 性能验收](ops-tilelang-msopprof/SKILL.md) | 对齐发射日志与任务 CSV，按调用合计串行任务，报告中位数及频率异常。 |
| 准备提交或请求检视 | [算子送审](ops-tilelang-pr-review/SKILL.md) | 对照目标分支审查接口、资源、精度、测试和文档，指出阻塞项并排除无关改动。 |
| 确认 GitCode 门禁范围 | [增量 CI](ops-tilelang-incremental-ci/SKILL.md) | 预览本地差异，核验已推送 PR 的真实合并提交，解释选中的测试文件，先不发评论。 |

调优时先用静态预算排除漏块和超容量方案，实机验证正确性后再比较性能。流水图用来解释重叠与等待，正式时延取自独立的 `msopprof` 设备计时。多个阶段可以组合使用。

## 先试一个离线示例

在 `vllm_learning` 根目录运行。五个脚本本身只依赖 Python 标准库，建议 Python 3.10 或更高版本。此例不需要 NPU。

```bash
export OPS_TILELANG_SKILLS_DIR="$PWD/skills"
python3 "$OPS_TILELANG_SKILLS_DIR/ops-tilelang-performance-tuning/scripts/tile_budget.py" \
    --units 1310720 --cores 56 --mapping cyclic --plans 19456x4 8192x6 \
    --tile-multiple 256 --ub-bytes 245760 --align 32 --bytes-per-unit 2 1 --fixed-bytes 0
```

[FP4 打包](../quant_fp4_pack/algorithm.md)把相邻两个字节作为一对。输入 `2560×1024` 对应 1,310,720 对，每槽每对读 2 字节、写 1 字节。脚本按候选各输出一行 JSON。

| 每块对数 × 槽数 | 每核 UB | 总块数 | 末轮核数 | 发生同槽复用的核数 |
|---|---:|---:|---:|---:|
| 19456 × 4 | 228 KiB | 68 | 12 | 0 |
| 8192 × 6 | 144 KiB | 160 | 48 | 0 |

两组都还没有复用槽位。把 `--units` 改为 `4358145`，可检查四槽方案在第五轮只余一对时的复用边界。模型只检查给定映射和容量假设，不能据此认定哪组更快。

## 让 Agent 使用

**直接使用仓内文件。** 把对应 `SKILL.md` 的路径交给 Agent，指定目标算子仓、算子名和希望处理的范围。上面的环境变量需在执行命令的同一环境中设置。分析算子或预检 CI 时，工作目录切换到实际的 `ops-tilelang` 仓，保留指向本资料仓的绝对路径。

**安装到个人技能目录。** 以下 Bash 示例从 `vllm_learning` 根目录复制六个完整目录。默认安装到 Codex。使用 Claude Code 时将 `dest` 改为 `"$HOME/.claude/skills"`。先检查全部目标，遇到同名目录、文件或软链接就停止，不覆盖已有技能。

```bash
(
    set -eu
    dest="${CODEX_HOME:-$HOME/.codex}/skills"
    names=(performance-tuning graph-debug pipeline-trace msopprof pr-review incremental-ci)
    for name in "${names[@]}"; do
        dir="ops-tilelang-$name"
        test -f "skills/$dir/SKILL.md"
        if [ -e "$dest/$dir" ] || [ -L "$dest/$dir" ]; then
            printf '已存在，请先比较版本 %s\n' "$dest/$dir" >&2
            exit 1
        fi
    done
    mkdir -p "$dest"
    for name in "${names[@]}"; do
        cp -R "skills/ops-tilelang-$name" "$dest/"
    done
)
```

复制后启动新的 Agent 会话。使用已安装的 Codex 副本时可取消 `OPS_TILELANG_SKILLS_DIR`，命令默认查找 `${CODEX_HOME:-$HOME/.codex}/skills`。使用其他目录时将该变量指向六个目录的共同父目录。复制安装不会自动同步仓库更新。

例如，在 Codex 中可以直接输入下面的任务。

> 使用 $ops-tilelang-performance-tuning 检查 quant_fp4_pack 的中等形状调度。只做离线分析，列出两组候选的负载和要补的边界测试。

> 使用 $ops-tilelang-graph-debug 核对这份 pytest 日志，区分 Dynamo 断图、设备重捕获和意外回退。标明缺少的证据。

如需让同一工作区的 Agent 持续遵守，可将下段规则合并到现有的个人或工作区 `AGENTS.md`、`CLAUDE.md`。保留原有项目约束。

> 开发和检视 Ascend 算子时，设备由调用方选择，设备一致性交给 TileLang。默认输入为 ND，在文档中明确，算子不切卡、不检查设备类型或物理格式。新增特殊格式支持先讨论。除测试外只分配未初始化的输出和工作区，确保有效输出完整写入。
>
> 按任务使用 `ops-tilelang-performance-tuning`、`ops-tilelang-graph-debug`、`ops-tilelang-pipeline-trace`、`ops-tilelang-msopprof` 和 `ops-tilelang-pr-review`。涉及 `cann/ops-tilelang` 的开发、检视、推送和门禁时遵守 `ops-tilelang-incremental-ci`。默认只允许增量 UT。

## 工具和证据边界

| 脚本 | 所需输入 | 结果怎么读 |
|---|---|---|
| [tile_budget.py](ops-tilelang-performance-tuning/scripts/tile_budget.py) | 逻辑单位、实际映射、核数和缓冲预算 | 每候选的容量、覆盖和复用情况。不同映射分开运行。 |
| [check_replay.py](ops-tilelang-graph-debug/scripts/check_replay.py) | 串行 pytest 日志及完整 node ID，或逐轮事件 JSON | 只验证事件序列，另核对数值、别名和状态。 |
| [inspect_trace.py](ops-tilelang-pipeline-trace/scripts/inspect_trace.py) | PipeTimeline 原始 JSON、同任务 CSV、预期核名 | [归档流水](../quant_fp4_pack/trace.json)只有 JSON，单独分析时返回 `review` 和退出码 1，仍可复核采样核与重叠率。 |
| [task_times.py](ops-tilelang-msopprof/scripts/task_times.py) | 一次采集目录、完整日志、形状和实际串行任务顺序 | 先核对任务数和频率，再看每次调用的合计时长。 |
| [preflight.py](ops-tilelang-incremental-ci/scripts/preflight.py) | Git、受信任的目标算子仓及其测试选择器。远端核验还需要访问 GitCode | `--base` 只做本地预览。`--pr` 核对远端合并提交并运行仓内选择器，脚本本身不发评论。 |

各脚本可用 `python3 脚本路径 --help` 查看参数。采集新数据或实机复测时还需要匹配的 Ascend 设备、CANN、PyTorch、torch_npu、TileLang 及相应工具。核数、容量、后端与测试 ID 以实际环境为准。

**公开操作需要独立授权。** 发送 `/compile` 前必须取得用户授权，确认没有重复请求，并在最新远端合并提交上得到退出码 0、`incremental` 和覆盖本次改动的非空测试清单。遇到 `full`、`skip`、版本变化或证据不足时停止触发。安装技能不会推送代码、启动 CI 或修改 PR。
