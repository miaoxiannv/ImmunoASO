#!/usr/bin/env python3
"""
OpenI CloudBrain Launcher for CausalAPA-v2 Phase 1 v2 (CisEncoderV2 + 4-Way Multi-SOTA Gate-1).
Supports multiple attached datasets (`causal_apa_v2_phase1_data` + `causal_apa_v2_phase1_v2_sota`)
and installs `borzoi-pytorch` + downloads `johahi/borzoi-replicate-0` via China HF mirror.
"""
import importlib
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
        ("borzoi_pytorch", "borzoi-pytorch"),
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
                "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", *missing,
            ])
        except Exception:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def extract_all_dataset_archives(dataset_root: Path, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    archives = sorted(
        list(dataset_root.rglob("*.zip"))
        + list(dataset_root.rglob("*.tar"))
        + list(dataset_root.rglob("*.tar.gz"))
    )
    print(f"[OpenI] Found {len(archives)} archives under {dataset_root}: {[a.name for a in archives]}", flush=True)
    for arc in archives:
        print(f"[OpenI] Extracting {arc.name} -> {work_dir} ...", flush=True)
        if arc.suffix == ".zip":
            with zipfile.ZipFile(arc, "r") as zf:
                zf.extractall(work_dir)
        else:
            with tarfile.open(arc, "r:*") as tf:
                tf.extractall(work_dir)

    # Reassemble ANY split-part groups (`p1data.part*`, `v2sota.part*`, etc.)
    for prefix in ["p1data.part", "v2sota.part"]:
        parts = sorted(
            list(dataset_root.rglob(f"{prefix}*")) + list(work_dir.rglob(f"{prefix}*")),
            key=lambda p: p.name,
        )
        uniq, seen = [], set()
        for p in parts:
            if p.name not in seen:
                seen.add(p.name)
                uniq.append(p)
        if uniq:
            reasm = work_dir / f"{prefix.replace('.', '_')}_reassembled.zip"
            print(f"[OpenI] Reassembling {len(uniq)} parts ({prefix}*) -> {reasm.name} ...", flush=True)
            with open(reasm, "wb") as out_f:
                for p in uniq:
                    out_f.write(p.read_bytes())
            with zipfile.ZipFile(reasm, "r") as zf:
                zf.extractall(work_dir)
            reasm.unlink(missing_ok=True)
            for p in uniq:
                if work_dir in p.parents:
                    p.unlink(missing_ok=True)


def stage_work_dir(dataset_root: Path, code_dir: Path, work_dir: Path) -> Path:
    extract_all_dataset_archives(dataset_root, work_dir)
    for sub in ["pillar1_mpra", "bcell_3aqtl", "aparent2_official", "v2_extra", "external_sota"]:
        dst = work_dir / sub
        if not dst.exists():
            cands = [p for p in list(dataset_root.rglob(sub)) + list(work_dir.rglob(sub)) if p.is_dir()]
            if cands:
                os.symlink(str(cands[0].resolve()), str(dst))
                print(f"[OpenI] Linked {dst} -> {cands[0].resolve()}", flush=True)
    for py_name in ["causal_apa_v2.py", "external_sota.py", "train_phase1_v2_and_sota.py"]:
        src = code_dir / py_name
        if src.exists():
            shutil.copy2(src, work_dir / py_name)
    for check_p in [
        work_dir / "pillar1_mpra" / "mpra_random_train.h5",
        work_dir / "v2_extra" / "mpra_v2_extra_train.h5",
        work_dir / "external_sota" / "PolyaStrength.h5",
        work_dir / "external_sota" / "borzoi_524kb_qtl_packed.npz",
    ]:
        print(f"[OpenI] Check {check_p.name}: exists={check_p.exists()} ({check_p.stat().st_size/1e6:.2f} MB)" if check_p.exists() else f"[OpenI] WARNING missing {check_p}", flush=True)
    return work_dir


def main():
    print("=== [OpenI CloudBrain] CausalAPA-v2 Phase 1 v2 + 4-Way Multi-SOTA Launcher ===", flush=True)
    subprocess.run("nvidia-smi", shell=True)
    ensure_packages()

    from c2net.context import prepare, upload_output
    c2net_context = prepare()
    dataset_path = Path(c2net_context.dataset_path)
    output_path = Path(c2net_context.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    code_dir = Path(__file__).resolve().parent
    print(f"[OpenI] code_dir={code_dir} | dataset_path={dataset_path} | output_path={output_path}", flush=True)

    work_dir = stage_work_dir(dataset_path, code_dir, Path("/tmp/causal_v2_phase1_v2"))

    env = os.environ.copy()
    env["CAUSAL_V2_WORK"] = str(work_dir)
    env["PHASE1_EPOCHS"] = os.environ.get("PHASE1_EPOCHS", "10")
    env["PHASE1_EPOCH_SAMPLES"] = os.environ.get("PHASE1_EPOCH_SAMPLES", "1600000")
    env["PHASE1_BATCH_SIZE"] = os.environ.get("PHASE1_BATCH_SIZE", "512")
    env["PHASE1_COMPILE"] = os.environ.get("PHASE1_COMPILE", "1")
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["PYTHONUNBUFFERED"] = "1"

    log_path = output_path / "phase1_v2_train.log"
    ret = -1
    try:
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(work_dir / "train_phase1_v2_and_sota.py")],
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
        out_src = work_dir / "phase1_v2_outputs"
        if out_src.exists():
            for p in out_src.iterdir():
                if p.is_file():
                    shutil.copy2(p, output_path / p.name)
                    print(f"[OpenI] Copied artifact -> {output_path / p.name} ({p.stat().st_size/1e6:.2f} MB)", flush=True)
        res_json = output_path / "phase1_v2_gate1_4sota_results.json"
        if res_json.exists():
            print("\n=== [FULL phase1_v2_gate1_4sota_results.json] ===", flush=True)
            print(res_json.read_text(encoding="utf-8"), flush=True)
            print("=== [END phase1_v2_gate1_4sota_results.json] ===\n", flush=True)
        print("[OpenI] Calling upload_output()...", flush=True)
        upload_output()
        print("[OpenI] upload_output() finished.", flush=True)

    if ret != 0:
        raise RuntimeError(f"train_phase1_v2_and_sota.py exited with code {ret}")


if __name__ == "__main__":
    main()
