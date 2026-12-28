#!/usr/bin/env python3
"""Read-only ops-tilelang test selection. Never posts a comment or runs pytest."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

UPSTREAM = "https://gitcode.com/cann/ops-tilelang.git"
CONFIG = ".gitcode/config/full_test_triggers.conf"
SCRIPTS = ".gitcode/scripts"
WORKFLOW = ".gitcode/workflows/ops-tilelang_actions.yml"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def git(root, *args, remote=False):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    if remote:
        for key in ("NO_PROXY", "no_proxy"):
            env[key] = ",".join(filter(None, [env.get(key), "gitcode.com"]))
    result = subprocess.run(["git", "-C", root, *args], env=env, capture_output=True, text=True, timeout=90)
    # Git diagnostics may include credentials in a configured remote URL.
    require(result.returncode == 0, f"git {args[0]} 失败，请检查仓库、提交或 GitCode 连接")
    return result.stdout.rstrip("\n")


def refs(repo, pr, target):
    git(repo, "check-ref-format", f"refs/heads/{target}")
    prefix = f"refs/merge-requests/{pr}"
    names = [f"refs/heads/{target}", f"{prefix}/head", f"{prefix}/merge"]
    data = git(repo, "ls-remote", "--refs", UPSTREAM, *names, remote=True)
    values = dict(line.split("\t")[::-1] for line in data.splitlines())
    require(all(n in values for n in names), "GitCode 尚未提供完整的目标、PR head 和 merge 引用")
    return tuple(values[n] for n in names)


def checked_merge(repo, root, snapshot):
    target, head, merge = snapshot
    require(git(repo, "rev-parse", "HEAD") == head, "当前 HEAD 与已推送的 PR head 不一致")
    git(root, "init", "--quiet")
    git(root, "fetch", "--quiet", "--no-tags", "--depth=2", UPSTREAM, merge, remote=True)
    git(root, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    parents = git(root, "show", "-s", "--format=%H %P", "HEAD").split()
    require(parents == [merge, target, head], "合并提交的两个父提交与目标、PR head 不匹配")
    print(f"target={target} head={head} merge={merge}", file=sys.stderr)
    return target


def preview(repo, ref, manifest):
    target = git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
    base = git(repo, "merge-base", "HEAD", target)
    tracked = git(repo, "diff", "--no-renames", "--name-only", "-z", base, "--")
    new = git(repo, "ls-files", "--others", "--exclude-standard", "-z")
    paths = sorted(set((tracked + new).split("\0")) - {""})
    for path in paths:
        require(path == path.strip() and path.splitlines() == [path], f"路径无法写入清单 {path!r}")
    manifest.write_text("".join(p + "\n" for p in paths), encoding="utf-8")
    print(f"本地预览，含未提交和未跟踪文件。base={base}，共 {len(paths)} 个路径", file=sys.stderr)
    return base


def selector(root, base, manifest):
    # Never execute a selector modified by the branch being inspected.
    controls = [
        CONFIG,
        WORKFLOW,
        *(
            f"{SCRIPTS}/{name}"
            for name in ("select_tests.py", "select_base_ref.py", "initializer_annotations.py", "ut.sh")
        ),
    ]
    changed = git(root, "diff", "--name-only", "--no-renames", base, "--", *controls)
    require(not changed, f"门禁或选择器有变更，请先人工核查全量规则\n{changed}")

    def run(name, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-B", root / SCRIPTS / name, "--root", root, *args],
            cwd=root,
            stdout=subprocess.PIPE,
            text=True,
            timeout=240,
        )
        require(result.returncode == 0, f"{name} 执行失败")
        return result.stdout.splitlines()

    if manifest is None:
        merge = git(root, "rev-parse", "HEAD")
        verified = run("select_base_ref.py", f"--merge-sha={merge}")
        require(verified == [base], "选择器没有返回已核对的第一父提交")
        extra = []
    else:
        if not manifest.stat().st_size:
            return ["skip"]
        extra = ["--changed-files", manifest]
    result = run("select_tests.py", "--full-test-triggers", root / CONFIG, f"--base-ref={base}", *extra)
    require(result and result[0] in {"full", "skip", "incremental"}, "选择器的模式为空或未知")
    if result[0] == "incremental":
        require(len(result) > 1, "增量测试清单为空")
        for name in result[1:]:
            path = root / name
            require(
                name.startswith("tests/")
                and ".." not in path.parts
                and path.resolve().is_relative_to(root / "tests")
                and path.is_file()
                and (path.match("test_*.py") or path.match("*_test.py")),
                f"无法验证增量目标 {name!r}",
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="算子工作仓路径")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base", help="本地预览所用的已核实目标分支或 SHA")
    mode.add_argument("--pr", type=int, help="核对 GitCode cann/ops-tilelang 的 PR 编号")
    parser.add_argument("--target", help="PR 目标分支，默认 master")
    args = parser.parse_args()
    repo = Path(git(args.repo, "rev-parse", "--show-toplevel")).resolve()
    with TemporaryDirectory(prefix="ops-ci-") as tmp:
        if args.pr is not None:
            require(args.pr > 0, "PR 编号须为正整数")
            target = args.target or "master"
            state = refs(repo, args.pr, target)
            root = Path(tmp)
            base = checked_merge(repo, root, state)
            result = selector(root, base, None)
            require(
                state == refs(repo, args.pr, target) and git(repo, "rev-parse", "HEAD") == state[1],
                "预检期间版本发生变化，请重新核对",
            )
            print("仅核对已推送的 PR 快照。未提交文件不在此次范围内。", file=sys.stderr)
        else:
            require(args.target is None, "--target 只适用于 --pr")
            manifest = Path(tmp) / "changed.txt"
            result = selector(repo, preview(repo, args.base, manifest), manifest)
    print(*result, sep="\n")
    return {"incremental": 0, "full": 1, "skip": 3}[result[0]]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        print(f"预检未通过，停止触发。{error}", file=sys.stderr)
        sys.exit(2)
