#!/usr/bin/env python3
"""
CausalAPA-v2 Phase 1 v2 Data Expansion & Multi-SOTA Benchmark Input Builder
===========================================================================
1. Recovers high-diversity `doubledope` (tc >= 5, ~580k new seqs) + unsaturated `tomm5`
   (tc >= 5, ~180k new seqs) from `combined_random_plasmid_library_v1_final.tar.gz`,
   strictly excluding ANY exact 205-nt overlap with:
     - existing `mpra_random_train.h5` (no duplicates)
     - frozen `mpra_random_val.h5` (zero leakage)
     - frozen `mpra_random_test.h5` (zero leakage)
     - frozen `mpra_measured_variants_test.parquet` (zero leakage)
   Outputs `mpra_v2_extra_train.h5` + `mpra_v2_extra_train_cuts205.npz`.

2. Builds exact native 240-nt cleavage-centered windows for `PolyaStrength`
   (Stroup & Ji, Nature Communications 2023):
     - All 21,734 MPRA measured human variants (`seq_ref_ext[152:392]` -> cleavage at idx 120)
     - All PAS sites of Primary Naive B (n=116), GEUVADIS LCL (n=90),
       Primary CD4+ T anchor (n=350), and Primary CD4+ T Full-QC (n=543) from `hg38.2bit`.

3. Builds exact 524,288-bp hg38 genomic windows (2-bit packed uint8) for `Borzoi`
   (Linder et al., Nature Genetics 2025, `johahi/borzoi-replicate-0`) covering ALL unique
   loci across Primary Naive B (116), GEUVADIS LCL (90), Primary CD4+ T anchor (350),
   and Primary CD4+ T Full-QC (543), with 100% ref-allele verification against `hg38.2bit`
   and exact PolyASite 2.0 proximal->distal PAS genomic coordinates.
"""

from __future__ import annotations

import bisect
import gzip
import io
import json
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
import twobitreader

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "causal_v2" / "raw"
APARENT_SUB = RAW_DIR / "aparent_sub"
P1_DIR = ROOT / "data" / "causal_v2" / "pillar1_mpra"
B_DIR = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl"
SOTA_DIR = ROOT / "data" / "public_benchmarks" / "external_sota"
HG38_2BIT = ROOT / "data_raw" / "hg38.2bit"

ALL_AUTO = {f"chr{i}" for i in range(1, 23)}
COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i
BASES_INV = np.array(list("ACGTN"))

BORZOI_LEN = 524_288
BORZOI_HALF = BORZOI_LEN // 2
MAX_PAS = 16


def rc(s: str) -> str:
    return s.upper().translate(COMP_DNA)[::-1]


def encode_u8(seqs: list[str], L: int = 205) -> np.ndarray:
    buf = np.frombuffer("".join(s[:L].upper() for s in seqs).encode("ascii"), dtype=np.uint8)
    return BASE_LUT[buf].reshape(len(seqs), L)


def decode_u8_to_bytes_set(u8_arr: np.ndarray) -> set[bytes]:
    return {row.tobytes() for row in u8_arr}


def pack_2bit(seq: str) -> tuple[np.ndarray, np.ndarray]:
    """Pack 524,288-bp ASCII DNA into 131,072 bytes (2 bits/base: A=0,C=1,G=2,T=3) + N positions int32."""
    arr = BASE_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    n_pos = np.flatnonzero(arr >= 4).astype(np.int32)
    b = np.where(arr >= 4, 0, arr).astype(np.uint8).reshape(-1, 4)
    packed = (b[:, 0] | (b[:, 1] << 2) | (b[:, 2] << 4) | (b[:, 3] << 6)).astype(np.uint8)
    return packed, n_pos


def build_extra_mpra_doubledope_tomm5() -> dict:
    t0 = time.time()
    print("\n=== [1] Recovering doubledope & unsaturated tomm5 (tc >= 5) from v1_final ===", flush=True)
    # Load existing train/val/test + measured variants for 100% zero-overlap guarantee
    seen_u8 = set()
    for sp_name in ["train", "val", "test"]:
        with h5py.File(P1_DIR / f"mpra_random_{sp_name}.h5", "r") as hf:
            arr = hf["seq_u8"][:]
            for r in arr:
                seen_u8.add(r.tobytes())
        print(f"  Indexed existing {sp_name} ({len(arr):,}); total seen={len(seen_u8):,}", flush=True)

    vdf = pd.read_parquet(P1_DIR / "mpra_measured_variants_test.parquet")
    v_ref_u8 = encode_u8(vdf["seq_ref_205"].tolist(), 205)
    v_var_u8 = encode_u8(vdf["seq_var_205"].tolist(), 205)
    for r in v_ref_u8:
        seen_u8.add(r.tobytes())
    for r in v_var_u8:
        seen_u8.add(r.tobytes())
    print(f"  Indexed 21,734 measured variants; total exclusion set={len(seen_u8):,}", flush=True)

    target_libs = {2, 5, 8, 11, 20}  # tomm5 (4 sublibs) + doubledope (0 constant bases!)
    v1_tar = APARENT_SUB / "combined_random_plasmid_library_v1_final.tar.gz"
    with tarfile.open(v1_tar, "r:gz") as tf:
        df = pd.read_csv(
            tf.extractfile("combined_random_plasmid_library_v1_final.csv"),
            usecols=["seq", "proximal_count", "distal_count", "total_count", "library", "library_index"],
            dtype={
                "seq": str, "proximal_count": np.int32, "distal_count": np.int32,
                "total_count": np.int32, "library": str, "library_index": np.int16,
            },
        )
        cuts_raw = sio.loadmat(io.BytesIO(tf.extractfile("combined_random_plasmid_library_v1_final_cuts.mat").read()))["cuts"].tocsr()

    mask = df["library_index"].isin(target_libs).values & (df["total_count"].values >= 5)
    idx_cand = np.flatnonzero(mask)
    df_c = df.iloc[idx_cand].reset_index(drop=True)
    cuts_c = cuts_raw[idx_cand, :205].tocsr().astype(np.int32)
    del df, cuts_raw

    seqs_205 = df_c["seq"].str.upper().str.slice(0, 205).tolist()
    u8_c = encode_u8(seqs_205, 205)

    # Sort descending by total_count so highest-depth record survives dedup
    order = np.argsort(-df_c["total_count"].values, kind="mergesort")
    keep = []
    for i in order:
        key = u8_c[i].tobytes()
        if key not in seen_u8:
            seen_u8.add(key)
            keep.append(i)
    keep = np.sort(np.array(keep, dtype=np.int64))
    df_k = df_c.iloc[keep].reset_index(drop=True)
    u8_k = u8_c[keep]
    cuts_k = cuts_c[keep].tocsr()

    prox = df_k["proximal_count"].values.astype(np.int32)
    dist = df_k["distal_count"].values.astype(np.int32)
    tot = df_k["total_count"].values.astype(np.int32)
    # Ensure exact cut sum consistency (proximal_count == cuts_k.sum(axis=1))
    cut_sums = np.asarray(cuts_k.sum(axis=1)).ravel().astype(np.int32)
    prox = cut_sums
    tot = prox + dist
    usage = (prox / np.maximum(tot, 1)).astype(np.float32)
    logodds = np.log((prox + 0.5) / (dist + 0.5)).astype(np.float32)
    lib_idx = df_k["library_index"].values.astype(np.int16)

    out_h5 = P1_DIR / "mpra_v2_extra_train.h5"
    with h5py.File(out_h5, "w") as hf:
        hf.create_dataset("seq_u8", data=u8_k, compression="gzip", compression_opts=4)
        hf.create_dataset("proximal_count", data=prox, compression="gzip", compression_opts=4)
        hf.create_dataset("distal_count", data=dist, compression="gzip", compression_opts=4)
        hf.create_dataset("total_count", data=tot, compression="gzip", compression_opts=4)
        hf.create_dataset("isoform_usage", data=usage, compression="gzip", compression_opts=4)
        hf.create_dataset("isoform_logodds", data=logodds, compression="gzip", compression_opts=4)
        hf.create_dataset("library_index", data=lib_idx, compression="gzip", compression_opts=4)

    out_npz = P1_DIR / "mpra_v2_extra_train_cuts205.npz"
    sp.save_npz(out_npz, cuts_k)

    counts_by_lib = df_k["library"].value_counts().to_dict()
    print(f"  Saved {len(df_k):,} ZERO-OVERLAP extra train seqs -> {out_h5.name} ({out_h5.stat().st_size/1e6:.2f} MB) + {out_npz.name} ({out_npz.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    for k, v in counts_by_lib.items():
        print(f"    +{v:7,d} {k}", flush=True)
    return {"n_extra": int(len(df_k)), "by_library": counts_by_lib}


def load_polyasite_loci():
    ps_path = RAW_DIR / "atlas.clusters.2.0.GRCh38.96.tsv.gz"
    by_cs = defaultdict(list)
    with gzip.open(ps_path, "rt", encoding="utf-8", errors="ignore") as f:
        f.readline()
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 10 or c[9] != "TE":
                continue
            ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
            if ch not in ALL_AUTO:
                continue
            rep, tpm = int(c[6]), float(c[4])
            if tpm < 0.05:
                continue
            by_cs[(ch, c[5])].append((rep, tpm))
    loci_by_cs = defaultdict(list)
    loci_mid_by_cs = {}
    for (ch, sd), sites in by_cs.items():
        sites.sort(key=lambda x: x[0])
        cur = [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000:
                cur.append(it)
            else:
                if len(cur) >= 2:
                    loci_by_cs[(ch, sd)].append(cur)
                cur = [it]
        if len(cur) >= 2:
            loci_by_cs[(ch, sd)].append(cur)
        loci_mid_by_cs[(ch, sd)] = [(min(x[0] for x in loc) + max(x[0] for x in loc)) // 2 for loc in loci_by_cs[(ch, sd)]]
    return loci_by_cs, loci_mid_by_cs


def find_cluster_pas_coords(loci_by_cs, loci_mid_by_cs, ch: str, sd: str, pos1: int) -> list[int]:
    """Return ordered proximal->distal PolyASite 2.0 cleavage coordinates (1-based) for the locus containing pos1."""
    mids = loci_mid_by_cs.get((ch, sd), [])
    loci = loci_by_cs.get((ch, sd), [])
    idx = bisect.bisect_left(mids, pos1)
    best_loc, best_d = None, 10**9
    for cand in range(max(0, idx - 3), min(len(loci), idx + 4)):
        loc = loci[cand]
        d = min(abs(pos1 - p[0]) for p in loc)
        if d < best_d:
            best_d, best_loc = d, loc
    assert best_loc is not None and best_d <= 150, f"No PAS cluster within 150bp for {ch}:{pos1}:{sd} (best_d={best_d})"
    loc_sites = sorted(best_loc, key=lambda x: x[0], reverse=(sd == "-"))
    if len(loc_sites) > MAX_PAS:
        top = sorted(loc_sites, key=lambda x: -x[1])[:MAX_PAS]
        loc_sites = sorted(top, key=lambda x: x[0], reverse=(sd == "-"))
    return [int(p[0]) for p in loc_sites]


def extract_polya240_windows(tb, ch: str, sd: str, pos1: int, ref_b: str, alt_b: str, pas_coords: list[int]) -> tuple[list[str], list[str]]:
    """Exact match to Stroup & Ji PolyaStrength get_window(): 240 nt centered at cleavage idx 120."""
    ch_len = len(tb[ch])
    ref_wins, alt_wins = [], []
    p0_idx = pos1 - 1  # 0-based genomic index of SNP
    for p_cs in pas_coords:
        # 1-based cleavage site -> 0-based cleavage index = p_cs - 1
        # On '+' strand: [cs - 120, cs + 120); on '-' strand: [cs - 119, cs + 121) then RC -> puts cs at idx 120
        cs0 = p_cs - 1
        s0 = cs0 - 120 + (1 if sd == "-" else 0)
        e0 = s0 + 240
        assert 0 <= s0 and e0 <= ch_len
        seg = tb[ch][s0:e0].upper()
        if s0 <= p0_idx < e0:
            rel = p0_idx - s0
            assert seg[rel] == ref_b, f"Ref mismatch {ch}:{pos1} got {seg[rel]} exp {ref_b}"
            seg_alt = seg[:rel] + alt_b + seg[rel + 1:]
        else:
            seg_alt = seg
        if sd == "-":
            ref_wins.append(rc(seg))
            alt_wins.append(rc(seg_alt))
        else:
            ref_wins.append(seg)
            alt_wins.append(seg_alt)
    return ref_wins, alt_wins


def build_sota_windows() -> dict:
    t0 = time.time()
    print("\n=== [2] Building PolyaStrength 240-nt & Borzoi 524,288-bp SOTA Inputs ===", flush=True)

    # 2A. MPRA 21,734 Measured Variants 240-nt cleavage-centered windows (from seq_ref_ext[152:392], CSE at 98..104, cut at 120)
    prep_tar = APARENT_SUB / "prepared_data.tar.gz"
    with tarfile.open(prep_tar, "r:gz") as tf:
        vdf = pd.read_csv(
            tf.extractfile("apa_variant_data/apa_variant_data_master_seq_variant_df.csv"),
            sep="\t",
            usecols=["seq_ref_ext", "seq_var_ext"],
            low_memory=False,
        )
    ref_240 = vdf["seq_ref_ext"].astype(str).str.upper().str.slice(152, 392)
    var_240 = vdf["seq_var_ext"].astype(str).str.upper().str.slice(152, 392)
    assert (ref_240.str.len() == 240).all() and (var_240.str.len() == 240).all()
    out_v240 = SOTA_DIR / "mpra_measured_variants_polya240.parquet"
    pd.DataFrame({"seq_ref_240": ref_240, "seq_var_240": var_240}).to_parquet(out_v240, index=False)
    print(f"  Saved 21,734 variant 240-nt windows -> {out_v240.name} ({out_v240.stat().st_size/1e6:.2f} MB)", flush=True)

    # 2B. Load PolyASite 2.0 + hg38.2bit and build 240-nt PolyaStrength + 524-kb Borzoi windows for ALL 4 3'aQTL tables
    loci_by_cs, loci_mid_by_cs = load_polyasite_loci()
    tb = twobitreader.TwoBitFile(str(HG38_2BIT))

    qtl_files = [
        ("primary_naive_b", "primary_naive_b_3aqtl_hg38_qc.parquet"),
        ("geuvadis_lcl", "geuvadis_lcl_qtd000113_3aqtl_hg38_qc.parquet"),
        ("primary_cd4t_n350", "primary_cd4_t_3aqtl_hg38_n350.parquet"),
        ("primary_cd4t_full_qc", "primary_cd4_t_3aqtl_hg38_full_qc.parquet"),
    ]

    uniq_loci = {}  # key -> metadata + packed 524kb seq
    polya240_map = {}  # dataset -> list of {ref_240_json, alt_240_json, pas_coords_json, borzoi_locus_key}

    for tag, fn in qtl_files:
        df = pd.read_parquet(B_DIR / fn)
        rows_meta = []
        for _, r in df.iterrows():
            ch = str(r["chrom"])
            pos1 = int(r["pos_hg38"])
            sd = str(r["strand"])
            ref_b = str(r["ref_hg38"]).upper()
            alt_b = str(r["alt_hg38"]).upper()
            n_pas_exp = int(r["n_pas"])

            pas_coords = find_cluster_pas_coords(loci_by_cs, loci_mid_by_cs, ch, sd, pos1)
            assert len(pas_coords) == n_pas_exp, f"PAS count mismatch {tag} {r['canonical_snp_hg38']}: {len(pas_coords)} != {n_pas_exp}"

            rw240, aw240 = extract_polya240_windows(tb, ch, sd, pos1, ref_b, alt_b, pas_coords)

            # Unique Borzoi 524-kb genomic locus key
            bkey = f"{ch}:{pos1}:{ref_b}:{alt_b}:{sd}:{pas_coords[0]}:{pas_coords[-1]}"
            if bkey not in uniq_loci:
                mid = (min(pas_coords) + max(pas_coords)) // 2
                ch_len = len(tb[ch])
                w_start = max(0, min(mid - BORZOI_HALF, ch_len - BORZOI_LEN))
                w_end = w_start + BORZOI_LEN
                p0_idx = pos1 - 1
                snp_off = p0_idx - w_start
                assert 0 <= snp_off < BORZOI_LEN
                seq524 = tb[ch][w_start:w_end].upper()
                assert len(seq524) == BORZOI_LEN
                assert seq524[snp_off] == ref_b, f"Borzoi 524kb ref mismatch at {bkey}"
                packed, n_pos = pack_2bit(seq524)
                uniq_loci[bkey] = {
                    "bkey": bkey,
                    "chrom": ch,
                    "strand": sd,
                    "pos_hg38": pos1,
                    "ref_hg38": ref_b,
                    "alt_hg38": alt_b,
                    "window_start_0based": int(w_start),
                    "snp_offset": int(snp_off),
                    "pas_coords_hg38": pas_coords,
                    "packed": packed,
                    "n_pos": n_pos,
                }

            rows_meta.append({
                "canonical_snp_hg38": str(r["canonical_snp_hg38"]),
                "borzoi_key": bkey,
                "pas_coords_json": json.dumps(pas_coords),
                "ref_240_json": json.dumps(rw240),
                "alt_240_json": json.dumps(aw240),
            })

        out_p = SOTA_DIR / f"{tag}_sota_aux.parquet"
        pd.DataFrame(rows_meta).to_parquet(out_p, index=False)
        print(f"  {tag:<22s}: n={len(rows_meta):3d} rows -> {out_p.name} (100% PAS & hg38.2bit verified)", flush=True)

    # Save compact compressed Borzoi 524-kb bundle (uint8 packed 2-bit array + JSON index)
    keys_list = sorted(uniq_loci.keys())
    packed_mat = np.stack([uniq_loci[k]["packed"] for k in keys_list], axis=0)  # (N_uniq, 131072) uint8
    n_offsets = []
    n_counts = []
    for k in keys_list:
        np_arr = uniq_loci[k]["n_pos"]
        n_offsets.append(np_arr)
        n_counts.append(len(np_arr))
    n_concat = np.concatenate(n_offsets) if n_offsets else np.zeros(0, dtype=np.int32)
    meta_list = [
        {k2: v2 for k2, v2 in uniq_loci[k].items() if k2 not in ("packed", "n_pos")}
        for k in keys_list
    ]
    out_bz = SOTA_DIR / "borzoi_524kb_qtl_packed.npz"
    np.savez_compressed(
        out_bz,
        packed_2bit=packed_mat,
        n_pos_concat=n_concat,
        n_pos_counts=np.array(n_counts, dtype=np.int32),
        meta_json=np.array(json.dumps(meta_list)),
    )
    print(f"  Saved Borzoi 524-kb packed bundle: {len(keys_list)} unique loci -> {out_bz.name} ({out_bz.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    return {"n_unique_borzoi_loci": len(keys_list), "borzoi_npz_mb": round(out_bz.stat().st_size / 1e6, 2)}


def main():
    SOTA_DIR.mkdir(parents=True, exist_ok=True)
    r1 = build_extra_mpra_doubledope_tomm5()
    r2 = build_sota_windows()
    summary = {"extra_mpra": r1, "sota_windows": r2}
    (SOTA_DIR / "phase1_v2_sota_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ALL PHASE 1 v2 + SOTA INPUTS BUILT & VERIFIED ===", flush=True)


if __name__ == "__main__":
    main()
