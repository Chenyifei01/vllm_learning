---
name: ops-tilelang-incremental-ci
description: 在 cann/ops-tilelang 算子开发、检视、rebase、推送、GitCode PR 门禁、/compile 和 CI 故障排查中使用。复用仓库选择器预判增量 UT，核对远端合并提交，阻止意外全仓 L0，追踪实际测试范围和结果。
---

# Ops-TileLang 增量 CI

只适用于 GitCode `cann/ops-tilelang` 及其开发副本。用户说的“增量编译”在这里对应 PR 的增量 UT。工作流收到同一条 `/compile`，由 `.gitcode/scripts/ut.sh` 调用选择器决定范围。不要猜测其他触发口令。

**默认只允许增量。** 只有远端预检成功、目标符合本次改动、用户已授权公开触发且没有重复请求时，才可发送一次 `/compile`。本技能不授予推送、改写分支或发布评论的权限。用户只要求排查时全程只读。

## 开发与本地预览

从正确的工作仓运行。先核实上游和目标分支，不能假定每份克隆的 `origin` 都指向上游。需要更新主线时先取最新目标，在授权范围内 rebase 或合并，保留其他任务的工作树和无关改动。

下面的示例只读取公开主线并预览当前差异。非 master 的 PR 按实际目标调整。预检脚本只做静态选择，不运行 pytest、不推送、不发评论。

```bash
check="${OPS_TILELANG_SKILLS_DIR:-${CODEX_HOME:-$HOME/.codex}/skills}/ops-tilelang-incremental-ci/scripts/preflight.py"
NO_PROXY=gitcode.com no_proxy=gitcode.com git fetch --no-tags https://gitcode.com/cann/ops-tilelang.git refs/heads/master &&
base=$(git rev-parse --verify FETCH_HEAD) &&
python3 "$check" --base "$base"
```

取主线失败时停止，不能复用旧的 FETCH_HEAD。只读排查可直接传入已核实的本地上游引用或仅运行下方远端预检。本地预览按共同祖先计算，含已提交、暂存、未暂存和未忽略的新文件。检查所有命中原因，保留传递依赖与动态引用选中的其他测试。按仓库要求运行相关测试并记录结果。当前普通增量默认 Auto、PTO，排除 benchmark。直接传路径给 `ut.sh` 会跳过选择逻辑，不能用它证明远端范围。

## 推送后、触发前

1. 进入已推送提交所在工作仓。在 GitCode 的 PR 页面或公开接口 `GET https://api.gitcode.com/api/v5/repos/cann/ops-tilelang/pulls/{编号}` 核对作者、状态、源分支、目标分支和提交。对应的 `/comments` 可查触发记录，注意分页。
2. 用下列命令检查真实合并树。将环境变量 `PR_NUMBER` 设为目标 PR 号，`--target` 使用已确认的目标分支。不要把示例中的历史 PR 作为默认值。

```bash
python3 "${OPS_TILELANG_SKILLS_DIR:-${CODEX_HOME:-$HOME/.codex}/skills}/ops-tilelang-incremental-ci/scripts/preflight.py" --pr "$PR_NUMBER" --target master
```

脚本在临时目录中按 CI 的 `--depth=2` 获取 GitCode 的 `refs/merge-requests/<编号>/merge`。它核对当前 HEAD、远端 PR head 和合并提交的两个父提交，再运行仓内 `select_base_ref.py --merge-sha` 与 `select_tests.py --base-ref`，结束前复查远端引用。此模式仅检查已推送内容。仓内选择器和工作流是依据，遇到流程变更先复核。

| 退出码 | 范围与处理 |
|---|---|
| 0 | 首行 `incremental`，随后是非空的测试文件清单。仅 `--pr` 结果可用于触发前核对，还要确认覆盖改动且无意外扩大。 |
| 1 | `full`。停止触发，按 stderr 提示定位文件、行号和规则。 |
| 2 | 版本不符、引用或父提交缺失、网络异常、工具变化、选择器异常或输出无效。停止并解决后复查。 |
| 3 | `skip`。没有选中功能测试，不能记作增量通过。若包含算子实现，先查明原因。 |

原始选择器即使选到 `full` 也可能返回 0。单独读取 stdout 的首行和 stderr 的理由，不能仅看进程是否成功。任何推送、rebase、目标更新、合并提交刷新都会使旧结论失效。不要在预检不通过时改测更小的文件集合来代替门禁。

## 处理全量原因

- 检查 `.gitcode/config/full_test_triggers.conf`。共享配置、测试基础设施、依赖和工作流等可能必须全跑。只剥离确实无关的变更。若必要改动只能全跑，向用户说明并等待明确的全量授权。
- 检查新增导出的 `__init__.py` 及被导入模块。保持原有初始化顺序，复用标准 `@torch.library.custom_op` 与 `register_fake`。新增模块级调用、动态导入、删除改名、未知路径或找不到关联测试都可能扩大范围。
- 不修改 CI 规则来缩小范围，不隐蔽注册副作用，不删必要校验或测试。若算子无法可靠检测某项输入约束，先验证真实行为，再按用户认可的接口约定处理并同步文档。
- PR #188 的旧提交因顶层 `torch.library.impl(..., 'Negative', ...)` 触发全量。此例保留元数据保护，记录调用者约束并移除额外注册，重新验证后才恢复增量。[#1349](https://gitcode.com/cann/ops-tilelang/actions/runs/d2da05e64b8a477294e51fff652e3c95/job/db8f2003609d48378d3107f787d412cf) 选中 3 个文件，包含另两个算子的动态引用。实际文件和数量以各 PR 的选择器结果为准。

## 触发与验收

- 触发前核对最新评论、Actions 和门禁标签。若当前版本已经通过，默认不重复触发。若有未消费的触发请求、运行中的同一 PR 或版本不清，先查明。仅在满足上述条件后，以普通 PR 评论单独发送一次 `/compile`。无运行号、网络超时、排队、取消或失败均不自动重复发。工作流可能按 PR 抢占。
- 对照 `1_Checkout.log` 的实际 merge SHA，必要时在临时仓库浅取日志中的实际 SHA，用 `git show -s --format='%H %P' "$MERGE_SHA"` 验证第一父提交为目标、第二父提交为期望的 PR head。事件可能乱序，Actions 的 `head_sha` 也可能是目标分支 SHA。用 Checkout 记录确认实际版本。
- 在 `2_run_st_test.log` 核对 `Incremental UT on N affected pytest file(s)` 与实际清单，分别记录两个后端的通过、失败及跳过。若出现 `Full L0 UT selected` 或 SHA 错位，立即告知用户，停止追加触发。未获授权不要取消运行。
- 等 PreBuild、CodeCheck、UT、后处理完成，核对最新 PR head 和 `ci-pipeline-passed`。报告运行链接、提交、范围和结果。缺日志时明确记录未核实项。不要记录凭据、带认证的 Git 地址或日志签名下载链接。
