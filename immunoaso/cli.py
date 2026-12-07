"""Unified CLI entry point for ImmunoASO-Design (`immunoaso`)."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from immunoaso import __version__, get_paths, has_cpp_accel
from immunoaso.accel import (
    chem_feat_batch_105,
    cpp_lib_path,
    nsga2_rank_crowding,
    scan_offtargets_2bit,
    tlr78_3mer_feat_batch,
)
from immunoaso.models.safety_chem import TLR78SafetyScorer
from immunoaso.pipeline.offtarget import (
    CLINICAL_REFERENCE_ASOS,
    scan_fasta_offtargets,
    scan_nuclear_offtargets_clinical,
)
from immunoaso.pipeline.v4_designer import (
    audit_wetlab_order_table,
    design_steric_asos_from_sequence,
    score_3utr_variant_v4,
    seq_to_onehot_nl4,
    write_order_audit_tsv,
)


def cmd_info(args):
    paths = get_paths(args.project_root)
    print(f"ImmunoASO-Design v{__version__}")
    print(f"  Project Root : {paths.root}")
    print(f"  C++17/OpenMP : {'ENABLED (' + cpp_lib_path() + ')' if has_cpp_accel() else 'DISABLED (Python fallback)'}")
    print("  Production Checkpoints:")
    for label, p in [
        ("M1    (CisEncoderV2)", paths.resolve_ckpt("causal_apa_v2_fcis_v2_best_ema.pt")),
        ("M2    (v4 RBP263 Spatial)", paths.rbp263_v4_ckpt),
        ("M3    (v4.2 CausalAPA 146-RBP)", paths.causal_apa_v4_2_ckpt),
        ("M3    (v4.0 CausalAPA 33-RBP)", paths.causal_apa_v4_ckpt),
        ("M4    (2026 Nat Immunol TLR7/8)", paths.tlr78_ckpt),
        ("Unified Route A+C (Locked)", paths.unified_route_ac_ckpt),
        ("Legacy M1-v3 (126-RBP)", paths.rbp_v3_ckpt),
        ("Legacy M3 (ASOptimizer LGBM)", paths.lgbm_chem_ckpt),
    ]:
        status = f"OK ({p.stat().st_size / 1e6:.2f} MB)" if p.exists() else "MISSING"
        print(f"    - {label:<30s}: {status}")


def cmd_bench_cpp(args):
    print(f"=== ImmunoASO C++17 + OpenMP vs Pure Python Benchmark (C++ active={has_cpp_accel()}) ===")
    rng = np.random.default_rng(42)

    bases = np.array(list("ACGT"))
    queries = ["".join(rng.choice(bases, 18)) for _ in range(20)]
    tx_small = ["".join(rng.choice(bases, 2000)).encode("ascii") for _ in range(100)]
    t0 = time.perf_counter()
    c_py = scan_offtargets_2bit(queries, tx_small, use_cpp=False)
    t_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    c_cpp = scan_offtargets_2bit(queries, tx_small, use_cpp=True)
    t_cpp = time.perf_counter() - t0
    assert np.array_equal(c_py, c_cpp), "Off-target mismatch!"
    print(f"  [1] Off-Target 0/1/2-mm (20 ASOs x 200k nt): Python={t_py*1000:.1f} ms | C++17={t_cpp*1000:.2f} ms | Speedup={t_py/max(t_cpp,1e-9):.1f}x")

    tx_big = tx_small * 250
    t0 = time.perf_counter()
    _ = scan_offtargets_2bit(queries, tx_big, use_cpp=True)
    t_50m = time.perf_counter() - t0
    print(f"      -> C++17+OpenMP Full Throughput (20 ASOs x 50M nt): {t_50m:.3f} s ({50.0/t_50m:.1f} M nt/s)")

    objs = rng.random((400, 4), dtype=np.float32)
    t0 = time.perf_counter()
    r_py, _, _ = nsga2_rank_crowding(objs, use_cpp=False)
    t_py = time.perf_counter() - t0
    t0 = time.perf_counter()
    r_cpp, _, _ = nsga2_rank_crowding(objs, use_cpp=True)
    t_cpp = time.perf_counter() - t0
    assert np.array_equal(r_py, r_cpp), "NSGA-II rank mismatch!"
    print(f"  [2] NSGA-II Pareto Sort (N=400, 4 obj)     : Python={t_py*1000:.1f} ms | C++17={t_cpp*1000:.2f} ms | Speedup={t_py/max(t_cpp,1e-9):.1f}x")

    chems_pool = np.array(list("dCLMO"))
    seqs = ["".join(rng.choice(bases, 18)) for _ in range(4000)]
    chems = ["".join(rng.choice(chems_pool, 18)) for _ in range(4000)]
    vocab = {"A": 1, "C": 2, "L": 3, "M": 4, "O": 5, "d": 6}
    is_ps = np.ones(4000, dtype=np.float32)
    dg = rng.uniform(-5.0, 0.0, size=4000).astype(np.float32)
    t0 = time.perf_counter()
    f_py = chem_feat_batch_105(seqs, chems, vocab, is_ps, dg, use_cpp=False)
    t_py = time.perf_counter() - t0
    t0 = time.perf_counter()
    f_cpp = chem_feat_batch_105(seqs, chems, vocab, is_ps, dg, use_cpp=True)
    t_cpp = time.perf_counter() - t0
    assert np.allclose(f_py, f_cpp, atol=1e-5), "Chem feat mismatch!"
    print(f"  [3] 105-dim ASO Chem Features (N=4,000)    : Python={t_py*1000:.1f} ms | C++17={t_cpp*1000:.2f} ms | Speedup={t_py/max(t_cpp,1e-9):.1f}x")

    r_bases = np.array(list("ACGU"))
    c3_pool = np.array(list("mdr"))
    b3 = ["".join(rng.choice(r_bases, 3)) for _ in range(20000)]
    c3 = ["".join(rng.choice(c3_pool, 3)) for _ in range(20000)]
    t0 = time.perf_counter()
    t_f_py = tlr78_3mer_feat_batch(b3, c3, use_cpp=False)
    t_py = time.perf_counter() - t0
    t0 = time.perf_counter()
    t_f_cpp = tlr78_3mer_feat_batch(b3, c3, use_cpp=True)
    t_cpp = time.perf_counter() - t0
    assert np.allclose(t_f_py, t_f_cpp, atol=1e-6), "TLR7/8 3-mer feat mismatch!"
    print(f"  [4] 54-dim TLR7/8 3-mer Features (N=20,000): Python={t_py*1000:.1f} ms | C++17={t_cpp*1000:.2f} ms | Speedup={t_py/max(t_cpp,1e-9):.1f}x")


def cmd_score_aso(args):
    paths = get_paths(args.project_root)
    scorer = TLR78SafetyScorer(paths.tlr78_ckpt)
    rep = scorer.score_aso(args.seq, chem_pat=args.chem, use_5mc=not args.no_5mc)
    gate = "PASS" if rep.passes_hard_safety_gate else f"FAIL ({'; '.join(rep.hazard_reasons)})"
    print(f"ASO Sequence   : {rep.aso_dna} ({rep.chem_pat})")
    print(f"Hard Gate      : {gate}")
    print(f"Stealth v2.0   : {rep.stealth_v2:.1f} / 100")
    print(f"Human TLR8     : {rep.max_htlr8:.3f}x shielded (raw 2'-OMe={rep.raw_2ome_max_htlr8:.3f}x; worst={rep.worst_htlr8_trimer}@{rep.worst_htlr8_pos})")
    print(f"Human TLR7     : {rep.mean_htlr7:.3f} mean | 5'-3mer {rep.five_prime_3mer} hTLR7={rep.five_prime_htlr7:.3f}"
          + (f", mTLR7={rep.five_prime_mtlr7:.3f}" if rep.five_prime_mtlr7 is not None else ""))
    if rep.is_5p_tlr7_antagonist_confounder:
        print("  [WARN] 5'-2'-OMe-G TLR7 antagonist confounder detected (match 5'-3mer in NT control!)")
    if rep.is_human_mouse_tlr7_divergent:
        print("  [WARN] Human vs mouse TLR7 5'-3mer divergence >= 0.30 (PMC13043311)")
    print(f"PBMC IFN-a     : {rep.mean_pbmc_ifna:.3f} (mean 3-mer)")
    print(f"Synthesis Order: {rep.synthesis_notation}")


def cmd_optimize_chem(args):
    paths = get_paths(args.project_root)
    scorer = TLR78SafetyScorer(paths.tlr78_ckpt)
    pat, before, after = scorer.optimize_sugar_shield(
        args.seq,
        base_chem_pat=args.base_chem,
        prefer=args.prefer,
        use_5mc=not args.no_5mc,
    )
    nt_seq, nt_rep = scorer.design_matched_nt_control(args.seq, pat, use_5mc=not args.no_5mc)
    print(f"Target ASO     : {after.aso_dna}")
    print(f"Before Shield  : chem={before.chem_pat} | max_hTLR8={before.max_htlr8:.3f}x | gate={'PASS' if before.passes_hard_safety_gate else 'FAIL'}")
    print(f"After  Shield  : chem={pat} | max_hTLR8={after.max_htlr8:.3f}x | stealth={after.stealth_v2:.1f}/100 | gate={'PASS' if after.passes_hard_safety_gate else 'FAIL'}")
    print(f"Synthesis Order: {after.synthesis_notation}")
    print(f"Matched NT Ctrl: {nt_seq} | max_hTLR8={nt_rep.max_htlr8:.3f}x | hTLR7={nt_rep.mean_htlr7:.3f} | 5'-3mer={nt_rep.five_prime_3mer}")
    print(f"NT Synth Order : {nt_rep.synthesis_notation}")


def cmd_scan_offtarget(args):
    seqs = [s.strip().upper() for s in args.seqs.split(",") if s.strip()]
    excl = [e.strip() for e in args.exclude.split(",") if e.strip()] if args.exclude else ()
    if args.with_clinical_refs:
        for ref_name, ref_info in CLINICAL_REFERENCE_ASOS.items():
            seqs.append(ref_info["aso_dna"])
    t0 = time.perf_counter()
    if args.clinical:
        reps, n_tx, n_nt = scan_nuclear_offtargets_clinical(
            seqs, Path(args.fasta), exclude_substrings=excl, core_len=args.core_len
        )
        dt = time.perf_counter() - t0
        print(f"Clinical Nuclear Pre-mRNA Scan: {n_tx:,} sequences ({n_nt/1e6:.2f}M nt) in {dt:.2f}s (C++17/OpenMP={has_cpp_accel()})")
        ref_lookup = {v["aso_dna"]: k for k, v in CLINICAL_REFERENCE_ASOS.items()}
        for r in reps:
            tag = f" [REF:{ref_lookup[r.aso_dna]}]" if r.aso_dna in ref_lookup else ""
            print(
                f"  {r.aso_dna}{tag} : full(0/1/2mm)={r.full_0mm}/{r.full_1mm}/{r.full_2mm} | "
                f"core{r.core_len}(0/1mm_max)={r.core_0mm_max}/{r.core_1mm_max} | "
                f"burden={r.weighted_nuclear_burden:.1f} | tier={r.clinical_risk_tier}"
            )
    else:
        counts, n_tx, n_nt = scan_fasta_offtargets(seqs, Path(args.fasta), exclude_substrings=excl)
        dt = time.perf_counter() - t0
        print(f"Scanned {n_tx:,} transcripts ({n_nt/1e6:.2f}M nt) in {dt:.2f}s (C++17/OpenMP={has_cpp_accel()})")
        for s, c in zip(seqs, counts):
            print(f"  {s} : 0mm={c[0]} | 1mm={c[1]} | 2mm={c[2]}")


def _try_load_rbp263(paths):
    if not paths.rbp263_v4_ckpt.exists():
        return None, None
    from immunoaso.models.rbp_encoder_263 import RBPFoundationEncoder263
    ck = torch.load(paths.rbp263_v4_ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = RBPFoundationEncoder263(**cfg)
    m.load_state_dict(ck["model_state_dict"], strict=True)
    m.eval()
    return m, list(ck["rbps"])


def _try_load_cis_v2(paths):
    p = paths.resolve_ckpt("causal_apa_v2_fcis_v2_best_ema.pt")
    if not p.exists():
        return None
    from immunoaso.models.causal_apa_v2 import CisEncoderV2
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck.get("ema_state_dict") or ck.get("state_dict") or ck
    cfg = ck.get("config", {})
    m = CisEncoderV2(
        channels=int(cfg.get("channels", sd["stem.weight"].shape[0])),
        n_libraries=int(cfg.get("n_libraries", sd["lib_bias_206.weight"].shape[0])),
    )
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


def cmd_audit_order(args):
    paths = get_paths(args.project_root)
    scorer = TLR78SafetyScorer(paths.tlr78_ckpt)
    in_path = Path(args.input)
    delim = "\t" if in_path.suffix.lower() in (".tsv", ".txt") else ","
    with open(in_path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter=delim))
    audited = audit_wetlab_order_table(rows, scorer, prefer_shield=args.prefer, use_5mc=not args.no_5mc)
    n_in = sum(1 for r in audited if r.input_gate_pass)
    n_out = sum(1 for r in audited if r.shielded_gate_pass)
    n_antag = sum(1 for r in audited if r.is_5p_tlr7_antagonist)
    print(
        f"Audited {len(audited)} wet-lab ASO orders | Input PASS={n_in}/{len(audited)} "
        f"-> Shielded PASS={n_out}/{len(audited)} | 5'-TLR7 antagonist flags={n_antag}"
    )
    if args.out:
        out_p = Path(args.out)
        write_order_audit_tsv(audited, out_p)
        print(f"Wrote audited order sheet -> {out_p}")
    else:
        for r in audited[:15]:
            print(
                f"  {r.name:<16s} | in_hTLR8={r.input_max_htlr8:.2f}x ({'PASS' if r.input_gate_pass else 'FAIL'}) "
                f"-> shield={r.shielded_max_htlr8:.2f}x ({'PASS' if r.shielded_gate_pass else 'FAIL'}) "
                f"| order={r.shielded_order_idt}"
            )


def cmd_design(args):
    paths = get_paths(args.project_root)
    scorer = TLR78SafetyScorer(paths.tlr78_ckpt)
    seq = args.seq.strip().upper().replace("U", "T")
    if len(seq) < 100:
        raise ValueError("Provide a sense 3'UTR target sequence of length >= 100 nt (ideally 1,024 nt centered on PAS).")
    rbp_sp = None
    rbp_names = None
    if len(seq) == 1024:
        rbp_enc, rbp_names = _try_load_rbp263(paths)
        if rbp_enc is not None:
            with torch.no_grad():
                x = torch.from_numpy(seq_to_onehot_nl4(seq))[None, :, :]
                rbp_sp = rbp_enc.extract_intrinsic(x)["p_spatial"][0].cpu().numpy()
    leads = design_steric_asos_from_sequence(
        seq, scorer, rbp_spatial_64=rbp_sp, rbp_names=rbp_names,
        aso_len=args.aso_len, top_k=args.top_k, prefer_shield=args.prefer, use_5mc=not args.no_5mc,
    )
    print(f"Designed {len(leads)} steric-blocking ASO leads (RBP263 spatial={'ON' if rbp_sp is not None else 'OFF'})")
    for rank, ld in enumerate(leads, 1):
        print(
            f"  #{rank:02d} offset={ld['offset_from_pas_nt']:+4d}nt | {ld['aso_dna_5to3']} | "
            f"stealth={ld['stealth_v2']:.1f} hTLR8={ld['shielded_max_htlr8']:.2f}x "
            f"rbp_cov={ld['rbp_footprint_score']:.3f} | {ld['synthesis_order_idt']}"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(leads, indent=2), encoding="utf-8")
        print(f"Saved leads JSON -> {args.out}")


def cmd_score_variant(args):
    paths = get_paths(args.project_root)
    rbp_enc, rbp_names = _try_load_rbp263(paths)
    cis_enc = _try_load_cis_v2(paths)
    res = score_3utr_variant_v4(
        args.wt_seq, args.alt_seq, rbp_encoder=rbp_enc, rbp_names=rbp_names, cis_encoder=cis_enc,
        top_k_rbps=args.top_k,
    )
    print(json.dumps(res, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="immunoaso", description="ImmunoASO v4.2 CLI")
    parser.add_argument("--project-root", default=None, help="Override project root directory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Show environment, C++17 core, and checkpoint inventory")
    p_info.set_defaults(func=cmd_info)

    p_bench = sub.add_parser("bench-cpp", help="Benchmark C++17+OpenMP acceleration vs pure Python")
    p_bench.set_defaults(func=cmd_bench_cpp)

    p_score = sub.add_parser("score-aso", help="Score ASO immunogenicity with PMC13043311 chemistry-aware TLR7/8 model")
    p_score.add_argument("--seq", required=True, help="ASO DNA sequence (5'->3')")
    p_score.add_argument("--chem", default=None, help="Chemistry pattern (O=2'-OMe, M=2'-MOE, L=LNA, d=DNA); defaults to uniform 2'-MOE")
    p_score.add_argument("--no-5mc", action="store_true", help="Disable 5-methylcytosine CpG protection")
    p_score.set_defaults(func=cmd_score_aso)

    p_opt = sub.add_parser("optimize-chem", help="Apply PMC13043311 sugar-shield rescue (2'-MOE/LNA) + matched NT control")
    p_opt.add_argument("--seq", required=True, help="ASO DNA sequence (5'->3')")
    p_opt.add_argument("--base-chem", default=None, help="Starting chemistry pattern (defaults to uniform 2'-OMe 'O'*L)")
    p_opt.add_argument("--prefer", default="M", choices=["M", "L"], help="Preferred sugar shield: M (2'-MOE) or L (LNA)")
    p_opt.add_argument("--no-5mc", action="store_true", help="Disable 5-methylcytosine CpG protection")
    p_opt.set_defaults(func=cmd_optimize_chem)

    p_aud = sub.add_parser("audit-order", help="Batch-audit wet-lab ASO order sheet against PMC13043311 safety gates")
    p_aud.add_argument("--input", required=True, help="Input CSV/TSV with aso_dna (and optional name, chem_pat)")
    p_aud.add_argument("--out", default=None, help="Optional output TSV path for audited & shielded order table")
    p_aud.add_argument("--prefer", default="M", choices=["M", "L"], help="Preferred sugar shield: M (2'-MOE) or L (LNA)")
    p_aud.add_argument("--no-5mc", action="store_true", help="Disable 5-methylcytosine CpG protection")
    p_aud.set_defaults(func=cmd_audit_order)

    p_des = sub.add_parser("design", help="Design steric-blocking ASO leads across a 1,024-nt PAS sequence")
    p_des.add_argument("--seq", required=True, help="Sense 3'UTR DNA/RNA sequence (1,024 nt centered on PAS)")
    p_des.add_argument("--aso-len", type=int, default=20, help="ASO length in nt (default: 20)")
    p_des.add_argument("--top-k", type=int, default=10, help="Number of non-overlapping leads to return")
    p_des.add_argument("--prefer", default="M", choices=["M", "L"], help="Preferred sugar shield: M (2'-MOE) or L (LNA)")
    p_des.add_argument("--no-5mc", action="store_true", help="Disable 5-methylcytosine CpG protection")
    p_des.add_argument("--out", default=None, help="Optional output JSON path for designed leads")
    p_des.set_defaults(func=cmd_design)

    p_var = sub.add_parser("score-variant", help="Score 3'UTR variant (WT vs ALT 1,024-nt) with CisEncoderV2 + RBP263")
    p_var.add_argument("--wt-seq", required=True, help="Reference 1,024-nt sense sequence centered on PAS")
    p_var.add_argument("--alt-seq", required=True, help="Alternate 1,024-nt sense sequence centered on PAS")
    p_var.add_argument("--top-k", type=int, default=10, help="Top gained/lost RBPs to report")
    p_var.set_defaults(func=cmd_score_variant)

    p_ot = sub.add_parser("scan-offtarget", help="Exact 0/1/2-mm or Kim-2023 clinical nuclear pre-mRNA off-target scan")
    p_ot.add_argument("--seqs", required=True, help="Comma-separated ASO DNA sequences (5'->3')")
    p_ot.add_argument("--fasta", required=True, help="Path to transcriptome or nuclear pre-mRNA .fa / .fa.gz")
    p_ot.add_argument("--exclude", default="", help="Comma-separated header substrings to exclude (e.g. target gene)")
    p_ot.add_argument("--clinical", action="store_true", help="Enable Kim et al. Nature 2023 end-trimmed core + feature-weighted scan")
    p_ot.add_argument("--core-len", type=int, default=14, help="Core length for end-trimmed scan (default: 14)")
    p_ot.add_argument("--with-clinical-refs", action="store_true", help="Append nusinersen & milasen clinical reference ASOs")
    p_ot.set_defaults(func=cmd_scan_offtarget)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
