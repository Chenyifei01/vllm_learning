"""Exercise real kernel bodies on host arrays, without ACL or timing data."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
COMPILER = shutil.which("g++")


@unittest.skipUnless(COMPILER, "g++ required for the C++17 host probe checks")
class NativeProbeTests(unittest.TestCase):
    def test_cpu_contract(self):
        self._run_native("native/fake_probe.cpp", "../bench")

    def test_rmsnorm_variants(self):
        self._run_native("native/fake_rms.cpp", "../rmsnorm")

    def _run_native(self, source, headers):
        # Some MinGW assemblers cannot open the Windows user's Unicode temp path.
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            env = dict(os.environ, TEMP=".", TMP=".", TMPDIR=".")
            exe = Path(folder) / ("probe.exe" if os.name == "nt" else "probe")
            subprocess.run(
                [COMPILER, "-save-temps=obj", "-std=c++17", "-O1", "-fno-fast-math", "-Wall", "-Wextra",
                 "-I", "../native", "-I", "../" + headers, "../" + source, "-o", exe.name],
                cwd=folder, env=env, check=True, timeout=90,
            )
            subprocess.run([exe], cwd=folder, env=env, check=True, timeout=30)
