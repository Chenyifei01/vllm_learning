#!/usr/bin/env python3
"""校验 docker-archive 镜像包（不依赖 docker）。

检查项：
  * manifest.json / config JSON 结构
  * rootfs.diff_ids 是否等于层 tar 的 sha256
  * 是否误打包了个人目录、凭据、宿主驱动等
  * 关键路径是否存在

用法：
  python3 inspect-image.py cann-tilelang-....tar.gz
"""
import hashlib
import json
import sys
import tarfile

KEY_PATHS = {
    "usr/local/Ascend/cann-9.3.0/set_env.sh",
    "usr/local/Ascend/cann",  # 指向 cann-9.3.0 的符号链接
    "usr/local/Ascend/cann-9.3.0/bin",
    "opt/venv/bin/python",
    "opt/venv/lib/python3.12/site-packages/tilelang/__init__.py",
    "etc/profile.d/ascend-cann.sh",
    "workspace",
}

# 这些前缀只允许出现目录本身，不允许有内容。
FORBIDDEN_PREFIXES = (
    "home/",
    "root/",
    "tmp/",
    "usr/local/Ascend/driver/",
    "var/log/",
    "var/cache/",
    "var/lib/apt/lists/",
    "usr/local/lib/node_modules/@anthropic-ai/",
    "usr/local/lib/node_modules/opencode-ai/",
    "proc/",
    "sys/",
    "dev/",
    "run/",
)
FORBIDDEN_FILES = {
    "etc/hosts",
    "etc/hostname",
    "etc/resolv.conf",
    "etc/machine-id",
    ".dockerenv",
}


class HashingReader:
    """边读边算 sha256 的文件包装。"""

    def __init__(self, fileobj, digest):
        self.fileobj = fileobj
        self.digest = digest
        self.size = 0

    def read(self, n=-1):
        data = self.fileobj.read(n)
        if data:
            self.digest.update(data)
            self.size += len(data)
        return data


def norm(name):
    if name.startswith("./"):
        name = name[2:]
    if name != "." and name.endswith("/"):
        name = name[:-1]
    return name


def main():
    if len(sys.argv) != 2:
        print(f"用法: {sys.argv[0]} <image.tar.gz>", file=sys.stderr)
        return 2
    path = sys.argv[1]

    manifest = None
    config = None
    config_name = None
    layer_name = None
    digest = hashlib.sha256()
    layer_size = 0
    entries = 0
    found = set()
    bad = []

    with tarfile.open(path, "r|gz") as outer:
        for member in outer:
            name = norm(member.name)
            if name == "manifest.json":
                manifest = json.load(outer.extractfile(member))
            elif config_name and name == config_name:
                config = json.load(outer.extractfile(member))
            elif config_name and name == layer_name:
                reader = HashingReader(outer.extractfile(member), digest)
                with tarfile.open(fileobj=reader, mode="r|") as layer:
                    for item in layer:
                        entries += 1
                        iname = norm(item.name)
                        if iname in KEY_PATHS:
                            found.add(iname)
                        if iname in FORBIDDEN_FILES:
                            bad.append(iname)
                        for prefix in FORBIDDEN_PREFIXES:
                            if iname.startswith(prefix) and iname != prefix:
                                bad.append(iname)
                                break
                layer_size = reader.size
            if manifest and not config_name:
                config_name = manifest[0]["Config"]
                layer_name = manifest[0]["Layers"][0]

    if manifest is None:
        print("FAIL: 找不到 manifest.json", file=sys.stderr)
        return 1
    if config is None:
        print(f"FAIL: 找不到 config {config_name}", file=sys.stderr)
        return 1

    actual = digest.hexdigest()
    expected = config["rootfs"]["diff_ids"][0].split(":", 1)[1]

    print(f"镜像标签   : {manifest[0]['RepoTags']}")
    print(f"config     : {config_name}")
    print(f"layer      : {layer_name}")
    print(f"层大小     : {layer_size / 1024**3:.2f} GiB")
    print(f"层条目数   : {entries}")
    print(f"diff_id    : {expected}")
    print(f"实际 sha256: {actual}")
    print(f"diff_id 校验: {'OK' if actual == expected else 'FAIL'}")
    print(f"Cmd        : {config['config'].get('Cmd')}")
    print(f"WorkingDir : {config['config'].get('WorkingDir')}")
    print("关键路径:")
    for p in sorted(KEY_PATHS):
        print(f"  {'OK  ' if p in found else 'MISS'} {p}")

    ok = actual == expected
    if bad:
        ok = False
        print(f"发现 {len(bad)} 个不应打包的路径，前 10 个：")
        for p in bad[:10]:
            print(f"  - {p}")
    if not found.issuperset(KEY_PATHS):
        ok = False

    print("结果:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
