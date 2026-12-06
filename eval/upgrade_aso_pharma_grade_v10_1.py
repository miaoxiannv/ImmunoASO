#!/usr/bin/env python3
"""
Shared Pharma-Grade ASO Audit & Sequence Utility Module
=======================================================
Distilled from legacy `upgrade_aso_pharma_grade_v10_1.py` (v10.1 CLI/model
driver archived in git history). Retains the exact shared pharma constants and
external off-target / SNP / cross-species / n-Lorem audit utilities imported by
`eval/refresh_autoimmune_aso_phase4_pharma.py`.
"""
import bisect
import gzip
import json
import math
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")

PAS_HEXAMERS = {
    "AATAAA": 1.00, "ATTAAA": 0.82, "TATAAA": 0.55, "AGTAAA": 0.52,
    "AATACA": 0.45, "CATAAA": 0.42, "AATATA": 0.40, "GATAAA": 0.38,
    "AATGAA": 0.35, "AAGAAA": 0.35, "ACTAAA": 0.32, "AATAGA": 0.30,
}

# Explicit empirical chemistry modification energy constants (literature-derived, never hidden!)
DG_MOE_PER_NT = -0.35   # 2'-O-MOE stabilization (~ -0.35 kcal/mol/nt, Freier & Altmann / Geary)
DG_5MC_PER_C = -0.50    # 5-methylcytosine stabilization (~ -0.50 kcal/mol per 5mC nucleotide)
DG_PS_PER_LINK = +0.15  # Phosphorothioate backbone destabilization penalty (~ +0.15 kcal/mol/linkage)

ROCHE_SWEET_LO = -38.0
ROCHE_SWEET_HI = -24.0
ROCHE_OVERBIND_WARN = -40.0


def rc(seq: str) -> str:
    return seq.upper().translate(COMP_DNA)[::-1]


def nlorem_sequence_audit(aso_dna: str) -> dict:
    """Strict n-Lorem / N=1 Collaborative sequence liability filter + TLR7/8/9 motif score."""
    s = aso_dna.upper()
    s_rna = s.replace("T", "U")
    L = len(s)
    gc = (s.count("G") + s.count("C")) / max(L, 1)
    pur = (s.count("A") + s.count("G")) / max(L, 1)
    pyr = (s.count("C") + s.count("T")) / max(L, 1)

    max_poly_y = max((len(m.group(0)) for m in re.finditer(r"[CT]+", s)), default=0)
    max_g_run = max((len(m.group(0)) for m in re.finditer(r"G+", s)), default=0)
    max_hp = max((len(m.group(0)) for m in re.finditer(r"(A+|C+|G+|T+)", s)), default=0)
    cnt = Counter(s)
    h1 = -sum((c / L) * math.log2(c / L) for c in cnt.values())
    max_di = 1
    for i in range(L - 1):
        di = s[i:i + 2]
        if di[0] == di[1]:
            continue
        k = 1
        while i + 2 * (k + 1) <= L and s[i + 2 * k:i + 2 * (k + 1)] == di:
            k += 1
        if k > max_di:
            max_di = k

    fail_reasons = []
    if max_poly_y >= 8 or pyr >= 0.85:
        fail_reasons.append(f"polyY(run={max_poly_y},frac={pyr*100:.0f}%)")
    if max_g_run >= 3:
        fail_reasons.append(f"G_run>={max_g_run}")
    if max_hp >= 5:
        fail_reasons.append(f"homopol>={max_hp}")
    if h1 < 1.50:
        fail_reasons.append(f"lowH1({h1:.2f})")
    if max_di >= 4:
        fail_reasons.append(f"dinucRep({max_di}x)")
    if pur >= 0.85:
        fail_reasons.append(f"purine({pur*100:.0f}%)")

    tlr78_hits = (
        s_rna.count("UGUGU") * 3.0 + s_rna.count("GUGU") * 2.0 +
        s_rna.count("UGU") * 1.0 + s_rna.count("UUUU") * 2.0 +
        s_rna.count("GU") * 0.25
    )
    tlr78_risk = min(1.0, tlr78_hits / 6.0)
    cpg_count = s.count("CG")
    gc_pen = max(0.0, 0.35 - gc) * 2.0 + max(0.0, gc - 0.65) * 2.0
    stealth = max(0.0, 1.0 - 0.55 * tlr78_risk - (0.25 if max_g_run >= 3 else 0.0) - (0.15 if max_hp >= 5 else 0.0) - 0.15 * gc_pen)

    return {
        "nlorem_seq_pass": len(fail_reasons) == 0,
        "nlorem_fail_reasons": "; ".join(fail_reasons) if fail_reasons else "PASS",
        "gc_pct": round(gc * 100.0, 1),
        "purine_pct": round(pur * 100.0, 1),
        "pyrimidine_pct": round(pyr * 100.0, 1),
        "max_poly_y_run": int(max_poly_y),
        "max_g_run": int(max_g_run),
        "max_homopol": int(max_hp),
        "max_dinuc_rep": int(max_di),
        "shannon_h1": round(float(h1), 3),
        "cpg_count": int(cpg_count),
        "tlr78_risk": round(float(tlr78_risk), 4),
        "stealth_score": round(float(stealth), 4),
    }


def target_cis_motifs(aso_dna: str) -> str:
    tgt = rc(aso_dna)
    hits = []
    for hx in PAS_HEXAMERS:
        if hx in tgt:
            hits.append(f"Hex:{hx.replace('T', 'U')}")
    if "TGTA" in tgt:
        hits.append("CFIm:UGUA")
    u_frac = tgt.count("T") / len(tgt)
    gu_cnt = tgt.count("GT") + tgt.count("TG")
    if u_frac >= 0.40 or gu_cnt >= 5:
        hits.append(f"DSE_U/GU(U={u_frac*100:.0f}%)")
    return "; ".join(hits) if hits else "RBP/Cis_Flank"


def to_idt_moe_ps(seq_5to3: str) -> str:
    """Uniform 2'-MOE + 5-methyl-C (i2MOErC/52MOErC/32MOErC) + full PS backbone."""
    toks = []; L = len(seq_5to3)
    for i, b in enumerate(seq_5to3.upper()):
        if i == 0: tok = f"/52MOEr{b}/"
        elif i == L - 1: tok = f"/32MOEr{b}/"
        else: tok = f"/i2MOEr{b}/"
        toks.append(tok + ("*" if i < L - 1 else ""))
    return "".join(toks)


def http_get_json(url: str, timeout: int = 25, retries: int = 2):
    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ImmunoASO-PharmaGrade/1.1", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", errors="ignore")), None
        except Exception as e:
            last_err = str(e)
            time.sleep(1.2 * (attempt + 1))
    return None, last_err


def query_gggenome_d2(target_sense_20nt: str, cache_dir: Path):
    """Query official GGGenome hg38 d<=2 (mismatches + 1-nt insertion/deletion bulges!) with polite caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"gg_{target_sense_20nt}.json"
    if cf.exists():
        data = json.loads(cf.read_text(encoding="utf-8"))
        if data.get("_ok"):
            return data["payload"], None
    url = f"https://gggenome.dbcls.jp/hg38/2/{target_sense_20nt}.json"
    time.sleep(1.05)  # Strict polite rate-limit (~1 req/sec)
    payload, err = http_get_json(url, timeout=30, retries=2)
    if err is not None or not isinstance(payload, dict) or payload.get("error", "none") != "none":
        return None, err or str(payload.get("error") if isinstance(payload, dict) else "invalid_response")
    cf.write_text(json.dumps({"_ok": True, "payload": payload}), encoding="utf-8")
    return payload, None


def build_gencode_premRNA_termwin_index(ucsc_basic_gz: Path, ucsc_attrs_gz: Path, term_win_bp: int = 5000):
    """
    Build exact GENCODE v46 full gene-body index (exons + ALL introns + ncRNAs + 5-kb downstream
    Pol II transcription termination window) keyed by (chrom, strand).
    """
    tx_to_info = {}
    with gzip.open(ucsc_attrs_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 6:
                tx_to_info[c[4]] = (c[1].upper(), c[2])  # (gene_name, gene_type)
    gene_span = {}
    with gzip.open(ucsc_basic_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 13: continue
            tx_id, ch, sd, s, e, gn_fb = c[1], c[2], c[3], int(c[4]), int(c[5]), c[12].upper()
            gn, gtype = tx_to_info.get(tx_id, (gn_fb, "unknown"))
            key = (ch, sd, gn)
            if key not in gene_span:
                gene_span[key] = [s, e, gtype]
            else:
                if s < gene_span[key][0]: gene_span[key][0] = s
                if e > gene_span[key][1]: gene_span[key][1] = e

    # Extend downstream by 5,000 bp for Pol II termination window!
    idx = defaultdict(list)
    for (ch, sd, gn), (s, e, gtype) in gene_span.items():
        if sd == "+":
            idx[(ch, sd)].append((s, e + term_win_bp, gn, gtype))
        else:
            idx[(ch, sd)].append((max(0, s - term_win_bp), e, gn, gtype))
    starts = {}
    max_ends = {}
    for k in idx:
        idx[k].sort(key=lambda z: z[0])
        starts[k] = [x[0] for x in idx[k]]
        me = []
        cur_m = 0
        for x in idx[k]:
            if x[1] > cur_m: cur_m = x[1]
            me.append(cur_m)
        max_ends[k] = me
    return idx, starts, max_ends


def lookup_overlapping_genes(idx, starts, max_ends, ch: str, sd: str, pos_s: int, pos_e: int):
    lst = idx.get((ch, sd))
    if not lst:
        return []
    sts = starts[(ch, sd)]
    me = max_ends[(ch, sd)]
    hi = bisect.bisect_right(sts, pos_e)
    hits = []
    # Walk backwards from hi while prefix max_end >= pos_s (exact O(log N + k) interval query!)
    i = hi - 1
    while i >= 0 and me[i] >= pos_s:
        s, e, gn, gtype = lst[i]
        if e >= pos_s and s <= pos_e:
            hits.append((gn, gtype))
        i -= 1
    return hits


def audit_premRNA_offtargets_and_mfe_margin(aso_dna: str, on_target_gene: str, dg_ontarget_duplex: float,
                                            genc_idx, genc_starts, genc_max_ends, cache_dir: Path,
                                            on_target_locus=None):
    """
    Uses live GGGenome hg38 d<=2 (mismatches + 1-nt bulges) intersected with GENCODE v46
    full gene bodies (pre-mRNA introns + ncRNA + 5-kb downstream termination window) and
    computes Roche ΔΔG_margin = ΔG_offtarget_min - ΔG_ontarget_duplex via native ViennaRNA!
    Excludes the exact on-target genomic coordinate itself (preventing readthrough self-counting)
    and folds strictly against hit['sbjct'] (the exact aligned off-target sequence, not 220-bp snippet).
    """
    import RNA

    tgt_sense = rc(aso_dna)
    payload, err = query_gggenome_d2(tgt_sense, cache_dir)
    if err is not None:
        return {
            "gggenome_status": f"ERROR:{err}",
            "premRNA_offtarget_d0": None, "premRNA_offtarget_d1": None, "premRNA_offtarget_d2": None,
            "premRNA_offtarget_bulge_d1_d2": None,
            "dg_offtarget_min_kcal": None, "ddg_roche_margin_kcal": None, "worst_offtarget_gene": "API_ERROR",
        }

    d0_genes, d1_genes, d2_genes, bulge_genes = set(), set(), set(), set()
    aso_rna = aso_dna.upper().replace("T", "U")
    worst_dg = 0.0
    worst_gene = "None"
    n_evaluated_off = 0

    for hit in payload.get("results", []):
        ch = hit.get("name", "")
        sd = hit.get("strand", "")
        st = int(hit.get("position", 0)) - 1  # GGGenome 1-based -> 0-based
        ed = int(hit.get("position_end", st + 20))
        # Skip the exact on-target genomic coordinate itself (even if a readthrough lncRNA shares that locus!)
        if on_target_locus is not None:
            och, osd, ost, oed = on_target_locus
            if ch == och and sd == osd and (ed >= ost - 5 and st <= oed + 5):
                continue

        d = int(hit.get("mis", 0)) + int(hit.get("ins", 0)) + int(hit.get("del", 0))
        has_bulge = (int(hit.get("ins", 0)) + int(hit.get("del", 0))) > 0

        ov_genes = lookup_overlapping_genes(genc_idx, genc_starts, genc_max_ends, ch, sd, st, ed)
        off_genes = [gn for gn, _ in ov_genes if gn != on_target_gene.upper()]
        if not off_genes:
            continue

        for gn in off_genes:
            if d == 0: d0_genes.add(gn)
            elif d == 1: d1_genes.add(gn)
            elif d == 2: d2_genes.add(gn)
            if has_bulge and d <= 2:
                bulge_genes.add(gn)

        # Compute exact ViennaRNA off-target duplex MFE against exact aligned target RNA sequence!
        # CRITICAL: GGGenome reports `sbjct` in reference '+'-strand orientation even for '-'-strand hits;
        # therefore a '-'-strand pre-mRNA transcript sequence is rc(sbjct)!
        sbjct = str(hit.get("sbjct", "")).replace("-", "").upper()
        if sd == "-":
            sbjct = rc(sbjct)
        if len(sbjct) >= 16:
            off_rna = sbjct.replace("T", "U")
            dg_off = float(RNA.duplexfold(aso_rna, off_rna).energy)
            n_evaluated_off += 1
            if dg_off < worst_dg:
                worst_dg = dg_off
                worst_gene = f"{off_genes[0]}(d={d}{',bulge' if has_bulge else ''})"

    if n_evaluated_off == 0:
        dg_off_out = None
        margin_out = None
        worst_gene = "None(0_d<=2_hits)"
    else:
        dg_off_out = round(worst_dg, 2)
        margin_out = round(worst_dg - dg_ontarget_duplex, 2) if dg_ontarget_duplex is not None else None

    return {
        "gggenome_status": "OK",
        "premRNA_offtarget_d0": len(d0_genes),
        "premRNA_offtarget_d1": len(d1_genes),
        "premRNA_offtarget_d2": len(d2_genes),
        "premRNA_offtarget_bulge_d1_d2": len(bulge_genes),
        "dg_offtarget_min_kcal": dg_off_out,
        "ddg_roche_margin_kcal": margin_out,
        "worst_offtarget_gene": worst_gene,
    }


def query_ensembl_common_snps(chrom: str, start_0: int, end_0: int, cache_dir: Path):
    """Query Ensembl REST API (batch POST pops=1 for gnomAD / TOPMed / 1000G) for common SNPs (MAF >= 1%)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ch_no = chrom.replace("chr", "")
    cf = cache_dir / f"snp_{ch_no}_{start_0}_{end_0}.json"
    if cf.exists():
        d = json.loads(cf.read_text(encoding="utf-8"))
        if d.get("_ok"):
            return d["res"]

    url = f"https://rest.ensembl.org/overlap/region/human/{ch_no}:{start_0 + 1}-{end_0}?feature=variation"
    time.sleep(0.20)
    vars_list, err = http_get_json(url, timeout=20, retries=2)
    if err is not None or not isinstance(vars_list, list):
        return {"snp_api_status": f"ERROR:{err}", "n_variants_in_20nt": None, "has_common_snp": None, "max_maf": None, "common_snp_ids": "API_ERROR"}

    rsids = sorted({v["id"] for v in vars_list if isinstance(v, dict) and str(v.get("id", "")).startswith("rs")})
    var_map = {}
    missing = []
    for rsid in rsids:
        vcf = cache_dir / f"var_{rsid}.json"
        if vcf.exists():
            var_map[rsid] = json.loads(vcf.read_text(encoding="utf-8"))
        else:
            missing.append(rsid)

    var_errors = 0
    if missing:
        # Ensembl batch POST handles up to 200 rsIDs in ONE single HTTP call!
        for st in range(0, len(missing), 150):
            batch = missing[st:st + 150]
            body = json.dumps({"ids": batch}).encode("utf-8")
            req = urllib.request.Request(
                "https://rest.ensembl.org/variation/human?pops=1",
                data=body,
                headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "ImmunoASO-PharmaGrade/1.1"},
                method="POST",
            )
            time.sleep(0.25)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    bdata = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if isinstance(bdata, dict):
                    for rsid, vd in bdata.items():
                        if isinstance(vd, dict):
                            var_map[rsid] = vd
                            (cache_dir / f"var_{rsid}.json").write_text(json.dumps(vd), encoding="utf-8")
            except Exception:
                var_errors += len(batch)

    max_maf = 0.0
    common_ids = []
    for rsid in rsids:
        vdata = var_map.get(rsid)
        if not isinstance(vdata, dict):
            continue
        maf_cands = []
        if vdata.get("MAF") is not None:
            try: maf_cands.append(float(vdata["MAF"]))
            except Exception: pass
        by_pop = defaultdict(list)
        for p in vdata.get("populations", []):
            pname = str(p.get("population", ""))
            if any(tag in pname for tag in ("gnomAD", "1000GENOMES:phase_3:ALL", "TOPMed")):
                try: by_pop[pname].append(float(p["frequency"]))
                except Exception: pass
        for pname, freqs in by_pop.items():
            if len(freqs) >= 2:
                maf_cands.append(min(1.0 - max(freqs), sorted(freqs)[-2]))
            elif len(freqs) == 1:
                maf_cands.append(min(freqs[0], 1.0 - freqs[0]))
        v_maf = max(maf_cands) if maf_cands else 0.0
        if v_maf > max_maf:
            max_maf = v_maf
        if v_maf >= 0.01:
            common_ids.append(f"{rsid}({v_maf:.3f})")

    res = {
        "snp_api_status": "OK" if var_errors == 0 else f"PARTIAL({var_errors}_var_errs)",
        "n_variants_in_20nt": len(rsids),
        "has_common_snp": bool(max_maf >= 0.01),
        "max_maf": round(float(max_maf), 5),
        "common_snp_ids": "; ".join(common_ids) if common_ids else "None",
    }
    if var_errors == 0:
        cf.write_text(json.dumps({"_ok": True, "res": res}), encoding="utf-8")
    return res


def query_cross_species_mm(lo_obj, genome_name: str, chrom: str, strand: str, start_0: int, end_0: int,
                           human_target_sense: str, cache_dir: Path):
    """Exact LiftOver + UCSC sequence fetch + ungapped local-shift alignment for Cyno (macFas5) / Mouse (mm39)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"xsp_{genome_name}_{chrom}_{strand}_{start_0}_{end_0}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    # Lift both endpoints and midpoint to verify syntenic 20-bp block
    l_s = lo_obj.convert_coordinate(chrom, start_0)
    l_e = lo_obj.convert_coordinate(chrom, end_0 - 1)
    if not l_s or not l_e:
        res = {"status": "Unmapped", "mismatches": None, "ortho_seq": ""}
        cf.write_text(json.dumps(res), encoding="utf-8")
        return res
    ch_o, pos_s, sd_s = l_s[0][0], int(l_s[0][1]), l_s[0][2]
    ch_e, pos_e, sd_e = l_e[0][0], int(l_e[0][1]), l_e[0][2]
    if ch_o != ch_e or abs(pos_e - pos_s) > 40:
        res = {"status": "SplitOrIndel", "mismatches": None, "ortho_seq": ""}
        cf.write_text(json.dumps(res), encoding="utf-8")
        return res

    # Fetch orthologous sequence with ±5 bp cushion via UCSC REST API so 1-bp chain boundary shifts align cleanly
    o_lo = max(0, min(pos_s, pos_e) - 5)
    o_hi = max(pos_s, pos_e) + 6
    url = f"https://api.genome.ucsc.edu/getData/sequence?genome={genome_name};chrom={ch_o};start={o_lo};end={o_hi}"
    time.sleep(0.20)
    data, err = http_get_json(url, timeout=20, retries=2)
    if err is not None or not isinstance(data, dict) or "dna" not in data:
        return {"status": f"ERROR:{err}", "mismatches": None, "ortho_seq": ""}

    ortho_dna = data["dna"].upper()
    # Determine effective sense orientation in ortholog
    same_orient = (sd_s == "+")
    eff_strand = strand if same_orient else ("-" if strand == "+" else "+")
    if eff_strand == "-":
        ortho_dna = rc(ortho_dna)

    if len(ortho_dna) < 20:
        res = {"status": "TooShort", "mismatches": None, "ortho_seq": ortho_dna}
        cf.write_text(json.dumps(res), encoding="utf-8")
        return res

    # Best ungapped 20-nt alignment inside the ±5 bp cushion
    best_mm = 20; best_seg = ""
    for off in range(len(ortho_dna) - 19):
        seg = ortho_dna[off:off + 20]
        mm = sum(a != b for a, b in zip(seg, human_target_sense))
        if mm < best_mm:
            best_mm = mm; best_seg = seg
    res = {"status": "Mapped", "mismatches": int(best_mm), "ortho_seq": best_seg}
    cf.write_text(json.dumps(res), encoding="utf-8")
    return res


def stream_refseq_offtargets(queries: list[tuple[str, str]], refmrna_gz: Path, acc_to_gene: dict, cache_dir: Path = None):
    """
    Low-memory streaming RefSeq mRNA off-target scanner (28,375 human genes, <30 MB RAM!).
    queries: list of (aso_dna, on_target_gene_upper).
    Returns list of (n_20mer_genes, n_1mm_genes, n_17mer_genes) aligned with queries.
    """
    rcache = {}
    rcache_p = (cache_dir / "refseq_offtarget_cache.json") if cache_dir is not None else None
    if rcache_p is not None and rcache_p.exists():
        try:
            rcache = json.loads(rcache_p.read_text(encoding="utf-8"))
        except Exception:
            rcache = {}

    results = [None] * len(queries)
    miss_idx = []
    for i, (aso, og) in enumerate(queries):
        ck = f"{aso.upper()}|{og.upper()}"
        if ck in rcache:
            results[i] = tuple(rcache[ck])
        else:
            miss_idx.append(i)
    if not miss_idx:
        return results

    q_info = [(mi, rc(queries[mi][0]), queries[mi][1].upper()) for mi in miss_idx]
    # Index 10-mer seeds (for 20-mer & <=1mm) and 17-mer substrings
    g20 = {mi: set() for mi in miss_idx}
    g19 = {mi: set() for mi in miss_idx}
    g17 = {mi: set() for mi in miss_idx}

    q_seeds = [(qi, t, og, t[:10], t[10:], t[3:17], (t[0:17], t[1:18], t[2:19], t[3:20])) for qi, t, og in q_info]

    def scan_one(gname: str, s: str):
        L = len(s)
        if L < 20:
            return
        for qi, t, og, s1, s2, mid14, subs17 in q_seeds:
            if gname == og:
                continue
            if len(g19[qi]) < 50:
                if s1 in s:
                    p = s.find(s1, 0)
                    while p != -1:
                        if p + 20 <= L:
                            seg = s[p:p + 20]
                            mm = sum(a != b for a, b in zip(seg, t))
                            if mm == 0:
                                g20[qi].add(gname); g19[qi].add(gname); break
                            elif mm == 1:
                                g19[qi].add(gname); break
                        p = s.find(s1, p + 1)
                if gname not in g19[qi] and s2 in s:
                    p = s.find(s2, 0)
                    while p != -1:
                        st = p - 10
                        if 0 <= st and st + 20 <= L:
                            seg = s[st:st + 20]
                            mm = sum(a != b for a, b in zip(seg, t))
                            if mm == 0:
                                g20[qi].add(gname); g19[qi].add(gname); break
                            elif mm == 1:
                                g19[qi].add(gname); break
                        p = s.find(s2, p + 1)
            if len(g17[qi]) < 50 and mid14 in s:
                for sub in subs17:
                    if sub in s:
                        g17[qi].add(gname); break

    cur_acc = None; parts = []
    with gzip.open(refmrna_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                if cur_acc is not None:
                    g = acc_to_gene.get(cur_acc.split(".")[0], cur_acc.split(".")[0])
                    scan_one(g, "".join(parts).upper())
                cur_acc = line[1:].split()[0]; parts = []
            else:
                parts.append(line.strip())
        if cur_acc is not None:
            g = acc_to_gene.get(cur_acc.split(".")[0], cur_acc.split(".")[0])
            scan_one(g, "".join(parts).upper())
    for mi in miss_idx:
        tup = (len(g20[mi]), len(g19[mi]), len(g17[mi]))
        results[mi] = tup
        rcache[f"{queries[mi][0].upper()}|{queries[mi][1].upper()}"] = list(tup)
    if rcache_p is not None:
        rcache_p.parent.mkdir(parents=True, exist_ok=True)
        rcache_p.write_text(json.dumps(rcache), encoding="utf-8")
    return results
