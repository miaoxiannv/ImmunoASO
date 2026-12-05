#!/usr/bin/env python3
"""
OpenI CloudBrain Training Task Entrypoint for CausalAPA-v2 Phase 1 (CisEncoder f_cis + Gate 1).
Uses c2net.context.prepare() / upload_output() and runs train_phase1_fcis_mpra.py on A100 GPU.
"""
import importlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


def ensure_packages():
    required = [
        ("h5py", "h5py"),
        ("pyarrow", "pyarrow"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
    ]
    missing = []
    for mod, pkg in required:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[OpenI] Installing missing packages: {missing}", flush=True)
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-q",
                "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", *missing
            ])
        except Exception:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def locate_and_stage_work_dir(dataset_root: Path, code_dir: Path, work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    # 1. Check if dataset files are already extracted directly
    h5_hits = list(dataset_root.rglob("mpra_random_train.h5"))
    if not h5_hits:
        # Step 1a: Extract any outer chunk zips (e.g. p1data_00.zip .. p1data_03.zip) or normal archives
        archives = sorted(
            list(dataset_root.rglob("*.zip"))
            + list(dataset_root.rglob("*.tar"))
            + list(dataset_root.rglob("*.tar.gz"))
        )
        print(f"[OpenI] Found archives in {dataset_root}: {[a.name for a in archives]}", flush=True)
        for arc in archives:
            print(f"[OpenI] Extracting {arc.name} -> {work_dir} ...", flush=True)
            if arc.suffix == ".zip":
                with zipfile.ZipFile(arc, "r") as zf:
                    zf.extractall(work_dir)
            else:
                with tarfile.open(arc, "r:*") as tf:
                    tf.extractall(work_dir)

        # Step 1b: Reassemble split parts (p1data.part00, p1data.part01, ...) if present
        parts = sorted(
            list(dataset_root.rglob("p1data.part*")) + list(work_dir.rglob("p1data.part*")),
            key=lambda p: p.name,
        )
        # Deduplicate by filename in case symlink/nested
        uniq_parts = []
        seen_names = set()
        for p in parts:
            if p.name not in seen_names:
                seen_names.add(p.name)
                uniq_parts.append(p)
        if uniq_parts:
            reassembled = work_dir / "phase1_a100_dataset_reassembled.zip"
            print(f"[OpenI] Reassembling {len(uniq_parts)} split parts -> {reassembled.name} ...", flush=True)
            with open(reassembled, "wb") as out_f:
                for p in uniq_parts:
                    out_f.write(p.read_bytes())
            with zipfile.ZipFile(reassembled, "r") as zf:
                zf.extractall(work_dir)
            reassembled.unlink(missing_ok=True)
            for p in uniq_parts:
                if work_dir in p.parents:
                    p.unlink(missing_ok=True)

        h5_hits = list(work_dir.rglob("mpra_random_train.h5"))

    if not h5_hits:
        raise FileNotFoundError(f"Could not locate mpra_random_train.h5 under {dataset_root} or {work_dir}")

    # Determine root containing pillar1_mpra/
    p1_dir = h5_hits[0].parent
    data_root = p1_dir.parent
    print(f"[OpenI] Located pillar1_mpra at: {p1_dir} (data_root={data_root})", flush=True)

    # Symlink or copy pillar1_mpra, bcell_3aqtl, aparent2_official into work_dir
    for sub in ["pillar1_mpra", "bcell_3aqtl", "aparent2_official"]:
        src = data_root / sub
        if not src.exists():
            # Fallback recursive search across dataset_root and work_dir
            cands = [p for p in list(dataset_root.rglob(sub)) + list(work_dir.rglob(sub)) if p.is_dir()]
            if cands:
                src = cands[0]
        dst = work_dir / sub
        if src.exists() and src.resolve() != dst.resolve():
            if dst.exists() or dst.is_symlink():
                if dst.is_symlink():
                    dst.unlink()
                else:
                    shutil.rmtree(dst)
            os.symlink(str(src.resolve()), str(dst))
            print(f"[OpenI] Linked {dst} -> {src.resolve()}", flush=True)

    # Copy code files into work_dir so `from causal_apa_v2 import ...` works cleanly
    for py_name in ["causal_apa_v2.py", "train_phase1_fcis_mpra.py"]:
        src = code_dir / py_name
        if src.exists():
            shutil.copy2(src, work_dir / py_name)
    return work_dir


def main():
    print("=== [OpenI CloudBrain] CausalAPA-v2 Phase 1 Launcher ===", flush=True)
    subprocess.run("nvidia-smi", shell=True)
    ensure_packages()

    # Initialize OpenI c2net context
    from c2net.context import prepare, upload_output
    c2net_context = prepare()
    dataset_path = Path(c2net_context.dataset_path)
    output_path = Path(c2net_context.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    code_dir = Path(__file__).resolve().parent
    print(f"[OpenI] code_dir={code_dir} | dataset_path={dataset_path} | output_path={output_path}", flush=True)

    work_dir = locate_and_stage_work_dir(dataset_path, code_dir, Path("/tmp/causal_v2_phase1"))

    env = os.environ.copy()
    env["CAUSAL_V2_WORK"] = str(work_dir)
    env["PHASE1_EPOCHS"] = os.environ.get("PHASE1_EPOCHS", "12")
    env["PHASE1_BATCH_SIZE"] = os.environ.get("PHASE1_BATCH_SIZE", "512")
    env["PHASE1_COMPILE"] = os.environ.get("PHASE1_COMPILE", "1")
    env["PYTHONUNBUFFERED"] = "1"

    log_path = output_path / "phase1_train.log"
    ret = -1
    try:
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(work_dir / "train_phase1_fcis_mpra.py")],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_f.write(line)
                log_f.flush()
            ret = proc.wait()
    finally:
        out_src = work_dir / "phase1_outputs"
        if out_src.exists():
            for p in out_src.iterdir():
                if p.is_file():
                    shutil.copy2(p, output_path / p.name)
                    print(f"[OpenI] Copied artifact -> {output_path / p.name} ({p.stat().st_size/1e6:.2f} MB)", flush=True)
        res_json = output_path / "phase1_gate1_results.json"
        if res_json.exists():
            print("\n=== [FULL phase1_gate1_results.json] ===", flush=True)
            print(res_json.read_text(encoding="utf-8"), flush=True)
            print("=== [END phase1_gate1_results.json] ===\n", flush=True)
        print("[OpenI] Calling upload_output()...", flush=True)
        upload_output()
        print("[OpenI] upload_output() finished.", flush=True)

    if ret != 0:
        raise RuntimeError(f"train_phase1_fcis_mpra.py exited with code {ret}")


if __name__ == "__main__":
    main()
