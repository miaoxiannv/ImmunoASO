#!/usr/bin/env python3
"""Cross-platform C++17 + OpenMP shared library builder for immunoaso."""
import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _win_short_path(p: str) -> str:
    if platform.system() != "Windows":
        return p
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW(p, buf, 1024)
    return buf.value if n > 0 else p


def build_cpp_core(force: bool = True) -> Path:
    root = Path(__file__).resolve().parent
    src = root / "immunoaso" / "csrc" / "immunoaso_core.cpp"
    sys_name = platform.system()
    if sys_name == "Windows":
        out = root / "immunoaso" / "csrc" / "immunoaso_core.dll"
    elif sys_name == "Darwin":
        out = root / "immunoaso" / "csrc" / "libimmunoaso_core.dylib"
    else:
        out = root / "immunoaso" / "csrc" / "libimmunoaso_core.so"

    if out.exists() and not force and out.stat().st_mtime >= src.stat().st_mtime:
        print(f"[build_cpp] Up to date: {out}")
        return out

    conda_gxx = Path.home() / ".local/share/mamba/envs/buildenv/bin/x86_64-conda-linux-gnu-g++"
    cxx = os.environ.get("CXX")
    if not cxx:
        cxx = str(conda_gxx) if conda_gxx.is_file() else shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++17 compiler (g++/clang++) found in PATH.")
    cxx = _win_short_path(cxx)

    env = os.environ.copy()
    tmp_dir = None
    junc_dir = None
    if sys_name == "Windows":
        pub = Path(os.environ.get("PUBLIC", r"C:\Users\Public"))
        tmp_dir = pub / "immunoaso_build_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env["TMP"] = env["TEMP"] = env["TMPDIR"] = str(tmp_dir)
        # If MinGW lives under a non-ASCII user directory, ld.exe cannot resolve its own libs.
        # Map its mingw64 root via a temporary ASCII NTFS directory junction (no admin needed).
        if not cxx.isascii():
            mingw_root = Path(cxx).parent.parent
            junc_dir = pub / "immunoaso_mingw64_junc"
            if junc_dir.exists():
                subprocess.run(["cmd", "/c", "rmdir", str(junc_dir)], capture_output=True)
            subprocess.run(["cmd", "/c", "mklink", "/J", str(junc_dir), str(mingw_root)], check=True, capture_output=True)
            cxx = str(junc_dir / "bin" / "g++.exe")
            env["PATH"] = str(junc_dir / "bin") + os.pathsep + env.get("PATH", "")
            env["GCC_EXEC_PREFIX"] = str(junc_dir / "lib" / "gcc").replace("\\", "/") + "/"
            env["LIBRARY_PATH"] = os.pathsep.join([
                str(junc_dir / "x86_64-w64-mingw32" / "lib"),
                str(junc_dir / "lib"),
            ])

    cmd = [cxx, "-O3", "-std=c++17", "-shared"]
    if sys_name == "Windows":
        cmd += ["-fopenmp", "-static", "-static-libgcc", "-static-libstdc++"]
    elif sys_name == "Darwin":
        cmd += ["-fPIC"]
    else:
        cmd += ["-fPIC", "-fopenmp"]
        prefix = Path(shutil.which(cxx) or cxx).absolute().parent.parent
        if (prefix / "conda-meta").is_dir():
            cmd.append(f"-Wl,-rpath,{prefix / 'lib'}")

    cmd += [src.name, "-o", out.name]
    print("[build_cpp] Running:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(src.parent), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 and sys_name == "Windows":
        cmd_fb = [cxx, "-O3", "-std=c++17", "-shared", "-fopenmp", "-static-libgcc", "-static-libstdc++", src.name, "-o", out.name]
        print("[build_cpp] Retrying without static libgomp:", " ".join(cmd_fb))
        res = subprocess.run(cmd_fb, cwd=str(src.parent), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if junc_dir and junc_dir.exists():
        subprocess.run(["cmd", "/c", "rmdir", str(junc_dir)], capture_output=True)
    if tmp_dir and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"C++ compilation failed (exit {res.returncode})")

    print(f"[build_cpp] Built successfully: {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


if __name__ == "__main__":
    build_cpp_core(force=True)
