# Agent 工作约定

本文件与 `CLAUDE.md` 保持同步，适用于所有自动化 agent。

## 分支策略：只保留 `main`

- 本仓库只保留 `main` 分支，不创建长期 feature/develop 分支；文档和代码变更直接提交到 `main`。
- 操作前先 `git fetch origin --prune`，以远端 `main` 为准。
- 如果发现其他分支：
  1. `git log --oneline main..<branch>` 检查 `main` 缺失的提交；
  2. 有独有内容的，先 merge 或 cherry-pick 到 `main`，验证文档链接/构建；
  3. 确认 `git log main..<branch>` 为空后，删除本地分支；
  4. 删除远端分支不可逆，必须先得到用户明确确认。
- 不做 force push，除非用户明确要求并确认影响范围。

## 推送与合规

- 推送前确认远端可见性；当前 `origin` 是公开 GitHub 仓库。
- 以下内容不得提交或推送到公开远端：
  - 内部 CANN 构建包、内部版本号、内部 registry/下载地址；
  - token、SSH key、`.netrc`、`.docker/config.json`、带凭据的 remote URL；
  - 标注“仅限公司内部流转”或被判定为内部资料的文档。
- 含内部信息的文档默认只留在本地；确需推送时，先脱敏并确认无内部标识，或改用私有远端。
- 推送前检查暂存区：`git diff --cached`，并扫描敏感词（内部、weekly、token、secret、AK/SK 等）。

## 文档与产物

- 文档放在对应主题目录，图片/数据放同目录或 `assets/`。
- 不提交镜像 tar、构建产物、`.o`、`__pycache__`；用 `.gitignore` 排除。
