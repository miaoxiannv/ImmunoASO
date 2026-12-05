#!/usr/bin/env python3
"""
OpenI CloudBrain Launcher: CausalAPA-v2 Phase 2 (Endogenous Geometry + 126-RBP Trans-Activity)
Extracts compact `p2_data.zip` + `p2_backbones.zip` (< 46 MiB each), runs `train_phase2_endogenous.py`
in strict float32 on Tesla V100S-32GB (~3-5 min total!), and uploads best EMA weights & full Gate-2
JSON results safely in `try...finally: upload_output()`.
"""
import importlib
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def ensure_packages():
    missing = []
    for mod, pkg in [("h5py", "h5py"), ("pyarrow", "pyarrow"), ("scipy", "scipy"), ("pandas", "pandas")]:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[OpenI P2] Installing {missing}...", flush=True)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", *missing])
        except Exception:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def extract_p2_archives(dataset_root: Path, work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    for name in ["p2_data.zip", "p2_backbones.zip"]:
        matches = list(dataset_root.rglob(name))
        assert matches, f"Missing {name} under {dataset_root}"
        print(f"[OpenI P2] Extracting {matches[0]} ({matches[0].stat().st_size/1e6:.2f} MB)...", flush=True)
        with zipfile.ZipFile(matches[0], "r") as zf:
            zf.extractall(work_dir)


def main():
    t0 = time.time()
    print("=== [OpenI CloudBrain: CausalAPA-v2 Phase 2 Endogenous Geometry + 126-RBP Axis] ===", flush=True)
    subprocess.run("nvidia-smi", shell=True)
    ensure_packages()

    from c2net.context import prepare, upload_output
    ctx = prepare()
    dataset_path = Path(ctx.dataset_path)
    output_path = Path(ctx.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    work_dir = Path("/tmp/causal_v2_phase2")
    extract_p2_archives(dataset_path, work_dir)

    # Apply any updated .py overrides from the Git repo root so bugfixes never require re-uploading dataset zips!
    repo_dir = Path(__file__).resolve().parent
    overrides = [
        (repo_dir / "causal_apa_v2.py", work_dir / "immunoaso" / "models" / "causal_apa_v2.py"),
        (repo_dir / "train_phase2_endogenous.py", work_dir / "train_phase2_endogenous.py"),
    ]
    for src, dst in overrides:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"[OpenI P2] Applied repo override: {src.name} -> {dst} ({src.stat().st_size} B)", flush=True)

    env = os.environ.copy()
    env["CAUSAL_V2_P2_WORK"] = str(work_dir)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PHASE2_EPOCHS", "60")

    train_script = work_dir / "train_phase2_endogenous.py"
    assert train_script.exists(), f"Missing {train_script}"

    log_file = output_path / "phase2_train.log"
    rc = 0
    try:
        with open(log_file, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(train_script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
            rc = proc.wait()
        print(f"[OpenI P2] train_phase2_endogenous.py exited rc={rc} in {time.time()-t0:.1f}s", flush=True)
    finally:
        out_sub = work_dir / "phase2_outputs"
        if out_sub.exists():
            for p in out_sub.glob("*"):
                if p.is_file():
                    shutil.copy2(p, output_path / p.name)
                    print(f"[OpenI P2] Staged output: {p.name} ({p.stat().st_size/1e6:.2f} MB)", flush=True)
        print("[OpenI P2] Calling upload_output()...", flush=True)
        upload_output()
        print("[OpenI P2] upload_output() complete.", flush=True)

    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
