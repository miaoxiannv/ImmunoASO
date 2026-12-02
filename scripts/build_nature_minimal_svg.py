#!/usr/bin/env python3
"""
Ultra-Minimalist Nature / DeepMind (Borzoi / AlphaGenome) Style Vector Architecture SVG
=======================================================================================
Strictly visual-first (ZERO explanatory text walls, ZERO heavy dashed cages, open white
canvas, thick soft-grey Borzoi flow arrows, crisp 1-2 word noun labels only, 0 lint errors).
All prose belongs in the Figure Caption, exactly like Nature / Science / ICLR Oral figures.
"""
from pathlib import Path
import math

OUT_DIR = Path(r"e:\Projects\04_项目管理\计算相关内容\immuno_apa_design\runs\v2_production\fig1_figgenie")
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 504, 210  # Sleek wide Nature double-column aspect (504 x 210 pt)
FONT = "'TeX Gyre Heros', 'Helvetica Neue', Helvetica, Arimo, Arial, sans-serif"

C = {
    "ink": "#0F172A",
    "muted": "#475569",
    "flow": "#E2E8F0",
    "flow_dark": "#94A3B8",
    "blue_l": "#DBEAFE", "blue_m": "#60A5FA", "blue_d": "#2563EB",
    "teal_l": "#CCFBF1", "teal_m": "#2DD4BF", "teal_d": "#0D9488",
    "viol_l": "#EDE9FE", "viol_m": "#A78BFA", "viol_d": "#7C3AED",
    "ambr_l": "#FEF3C7", "ambr_m": "#FBBF24", "ambr_d": "#D97706",
    "rose_l": "#FFE4E6", "rose_m": "#FB7185", "rose_d": "#E11D48",
    "grn_l":  "#D1FAE5", "grn_m":  "#34D399", "grn_d":  "#059669",
}


def signal_poly(x0, y_base, width, peaks, amp=9.0):
    pts = [f"{x0:.1f},{y_base:.1f}"]
    n = 56
    for i in range(n + 1):
        u = i / n
        x = x0 + u * width
        val = 0.05
        for c, h, s in peaks:
            val += h * math.exp(-0.5 * ((u - c) / s) ** 2)
        pts.append(f"{x:.1f},{y_base - min(val, 1.0) * amp:.1f}")
    pts.append(f"{x0 + width:.1f},{y_base:.1f}")
    return " ".join(pts)


def borzoi_stack(x, y, w, h, n_seg, fill, stroke, dx=2.0, dy=-2.0, n_layers=3):
    out = []
    for l in range(n_layers - 1, -1, -1):
        ox, oy = x + l * dx, y + l * dy
        out.append(f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{w:.1f}" height="{h:.1f}" rx="1" fill="{fill}" stroke="{stroke}" stroke-width="0.5"/>')
        sw = w / n_seg
        for i in range(1, n_seg):
            out.append(f'<line x1="{ox+i*sw:.1f}" y1="{oy:.1f}" x2="{ox+i*sw:.1f}" y2="{oy+h:.1f}" stroke="{stroke}" stroke-width="0.35" opacity="0.65"/>')
    return "\n    ".join(out)


def fat_arrow_r(x, y, length, sh=6.0, hl=7.0, hh=12.0, fill="#E2E8F0"):
    s, h = sh / 2, hh / 2
    x1, x2 = x + length - hl, x + length
    pts = f"{x:.1f},{y-s:.1f} {x1:.1f},{y-s:.1f} {x1:.1f},{y-h:.1f} {x2:.1f},{y:.1f} {x1:.1f},{y+h:.1f} {x1:.1f},{y+s:.1f} {x:.1f},{y+s:.1f}"
    return f'<polygon points="{pts}" fill="{fill}"/>'


def fat_arrow_d(x, y, length, sw=6.0, hl=6.0, hw=11.0, fill="#E2E8F0"):
    s, h = sw / 2, hw / 2
    y1, y2 = y + length - hl, y + length
    pts = f"{x-s:.1f},{y:.1f} {x+s:.1f},{y:.1f} {x+s:.1f},{y1:.1f} {x+h:.1f},{y1:.1f} {x:.1f},{y2:.1f} {x-h:.1f},{y1:.1f} {x-s:.1f},{y1:.1f}"
    return f'<polygon points="{pts}" fill="{fill}"/>'


def build_svg():
    # Tissue heatmap barcode
    hm_cols = ["#BFDBFE","#60A5FA","#2563EB","#1D4ED8","#93C5FD","#E2E8F0","#FEF3C7",
               "#FDE68A","#F59E0B","#D97706","#FED7AA","#E2E8F0","#FCA5A5","#FB7185","#E11D48","#BE123C"]
    hm = "".join(
        f'<rect x="{12 + i*5.6:.1f}" y="158" width="5.0" height="12" rx="0.6" fill="{col}"/>'
        for i, col in enumerate(hm_cols)
    )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}pt" height="{H}pt" font-family="{FONT}">
  <defs>
    <marker id="ab" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M0.5 1 L7 4 L0.5 7 z" fill="{C['blue_d']}"/>
    </marker>
    <marker id="av" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M0.5 1 L7 4 L0.5 7 z" fill="{C['viol_d']}"/>
    </marker>
    <marker id="aa" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M0.5 1 L7 4 L0.5 7 z" fill="{C['ambr_d']}"/>
    </marker>
    <marker id="ag" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M0.5 1 L7 4 L0.5 7 z" fill="{C['grn_d']}"/>
    </marker>
  </defs>

  <!-- Open Pure White Editorial Canvas (Nature / Borzoi style) -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- Subtle vertical section dividers (ultra-light, no heavy boxes) -->
  <line x1="114" y1="22" x2="114" y2="198" stroke="#E2E8F0" stroke-width="0.75" stroke-dasharray="2.5,2.5"/>
  <line x1="352" y1="22" x2="352" y2="198" stroke="#E2E8F0" stroke-width="0.75" stroke-dasharray="2.5,2.5"/>

  <!-- Panel Letters (bold, Nature lowercase a / b / c) -->
  <text x="8" y="14" font-size="9.0" font-weight="bold" fill="{C['ink']}">a</text>
  <text x="19" y="13.5" font-size="7.0" font-weight="bold" fill="{C['muted']}">16-kb Multi-Omics Input</text>

  <text x="122" y="14" font-size="9.0" font-weight="bold" fill="{C['ink']}">b</text>
  <text x="133" y="13.5" font-size="7.0" font-weight="bold" fill="{C['blue_d']}">ImmunoASO-v8.0 Oracle</text>

  <text x="360" y="14" font-size="9.0" font-weight="bold" fill="{C['ink']}">c</text>
  <text x="371" y="13.5" font-size="7.0" font-weight="bold" fill="{C['grn_d']}">Steric ASO &amp; ChemGT</text>

  <!-- ======================================================================= -->
  <!-- (a) PURE VISUAL GENOMIC TRACKS + GTEX BARCODE (Minimal text!)           -->
  <!-- ======================================================================= -->
  <g id="n:input_locus" data-kind="node">
    <!-- 16 kb scale bar -->
    <line x1="12" y1="26" x2="104" y2="26" stroke="{C['ink']}" stroke-width="0.6"/>
    <line x1="12" y1="24" x2="12" y2="28" stroke="{C['ink']}" stroke-width="0.6"/>
    <line x1="104" y1="24" x2="104" y2="28" stroke="{C['ink']}" stroke-width="0.6"/>
    <text x="58" y="24" font-size="6.0" fill="{C['muted']}" text-anchor="middle">16 kb</text>

    <!-- Gene Exon / 3'UTR track + pPAS & dPAS cleavage pins -->
    <line x1="12" y1="42" x2="104" y2="42" stroke="{C['ink']}" stroke-width="0.8"/>
    <rect x="16" y="38" width="14" height="8" rx="1" fill="{C['blue_d']}"/>
    <rect x="35" y="38" width="16" height="8" rx="1" fill="{C['blue_d']}"/>
    <rect x="51" y="40" width="49" height="4" rx="0.8" fill="{C['blue_m']}"/>
    <!-- pPAS & dPAS pins -->
    <line x1="65" y1="36" x2="65" y2="49" stroke="{C['rose_d']}" stroke-width="1.0"/>
    <circle cx="65" cy="36" r="2.0" fill="{C['rose_d']}"/>
    <text x="65" y="56" font-size="6.0" font-weight="bold" fill="{C['rose_d']}" text-anchor="middle">pPAS</text>
    <line x1="91" y1="36" x2="91" y2="49" stroke="{C['grn_d']}" stroke-width="1.0"/>
    <circle cx="91" cy="36" r="2.0" fill="{C['grn_d']}"/>
    <text x="91" y="56" font-size="6.0" font-weight="bold" fill="{C['grn_d']}" text-anchor="middle">dPAS</text>

    <!-- 3 Clean Genomic Signal Tracks (no box borders, pure Nature track style) -->
    <text x="12" y="71" font-size="6.0" fill="{C['blue_d']}">PhastCons</text>
    <polygon points="{signal_poly(46, 73, 58, [(0.16,0.75,0.06),(0.33,0.95,0.05),(0.78,0.85,0.06)], 10.0)}" fill="{C['blue_m']}" opacity="0.8"/>
    <line x1="46" y1="73" x2="104" y2="73" stroke="{C['blue_d']}" stroke-width="0.45"/>

    <text x="12" y="88" font-size="6.0" fill="{C['teal_d']}">RNA Struct</text>
    <polygon points="{signal_poly(46, 90, 58, [(0.22,0.70,0.07),(0.54,0.90,0.06),(0.86,0.60,0.08)], 10.0)}" fill="{C['teal_m']}" opacity="0.8"/>
    <line x1="46" y1="90" x2="104" y2="90" stroke="{C['teal_d']}" stroke-width="0.45"/>

    <text x="12" y="105" font-size="6.0" fill="{C['viol_d']}">GENCODE</text>
    <polygon points="{signal_poly(46, 107, 58, [(0.33,0.95,0.035),(0.78,0.82,0.04)], 10.0)}" fill="{C['viol_m']}" opacity="0.82"/>
    <line x1="46" y1="107" x2="104" y2="107" stroke="{C['viol_d']}" stroke-width="0.45"/>

    <!-- 256-bp Local Crop Zoom Box -->
    <rect x="59" y="62" width="12" height="48" rx="1.2" fill="none" stroke="{C['viol_d']}" stroke-width="0.85" stroke-dasharray="2,1.3"/>
    <text x="65" y="118" font-size="6.0" font-weight="bold" fill="{C['viol_d']}" text-anchor="middle">256 bp</text>
  </g>

  <!-- GTEx v10 68-Tissue Heatmap Strip -->
  <g id="n:input_gtex" data-kind="node">
    <text x="58" y="152" font-size="6.5" font-weight="bold" fill="{C['ink']}" text-anchor="middle">GTEx v10 (68 tissues)</text>
    {hm}
    <line x1="12" y1="173" x2="40" y2="173" stroke="{C['blue_d']}" stroke-width="0.7"/>
    <text x="26" y="181" font-size="6.0" fill="{C['blue_d']}" text-anchor="middle">Brain</text>
    <line x1="74" y1="173" x2="101" y2="173" stroke="{C['rose_d']}" stroke-width="0.7"/>
    <text x="87.5" y="181" font-size="6.0" font-weight="bold" fill="{C['rose_d']}" text-anchor="middle">Immune</text>
  </g>

  <!-- ======================================================================= -->
  <!-- (b) DUAL-RESOLUTION ORACLE (Borzoi U-Net + Enformer Attention + FiLM)   -->
  <!-- ======================================================================= -->
  <!-- Borzoi-style wide soft-grey flow arrows -->
  {fat_arrow_r(108, 52, 16, sh=6, hl=6, hh=11, fill="#E2E8F0")}
  {fat_arrow_r(108, 164, 16, sh=6, hl=6, hh=11, fill="#FEF3C7")}

  <!-- Top Branch: U-Net Multi-Scale Tensor Strips + Transformer Attention -->
  <g id="n:global_branch" data-kind="node">
    <!-- Multi-scale U-Net downsampling stack -->
    {borzoi_stack(128, 36, 42, 8.5, 8, C['blue_l'], C['blue_d'], dx=2.0, dy=-2.0, n_layers=3)}
    {borzoi_stack(136, 54, 28, 7.5, 5, C['blue_m'], C['blue_d'], dx=1.8, dy=-1.8, n_layers=3)}
    <text x="151" y="72" font-size="6.2" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">U-Net (8×)</text>

    {fat_arrow_r(176, 48, 13, sh=5, hl=5, hh=9, fill="#DBEAFE")}

    <!-- Enformer-style Transformer Key-Query Attention Icon -->
    <rect x="191" y="25" width="66" height="48" rx="3" fill="#F8FAFC" stroke="{C['blue_m']}" stroke-width="0.65"/>
    <text x="224" y="34" font-size="6.2" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">Transformer (8×)</text>
    <!-- Key tokens -->
    <rect x="196" y="39" width="7.5" height="6.5" rx="1" fill="#BFDBFE" stroke="{C['blue_d']}" stroke-width="0.45"/>
    <rect x="205.5" y="39" width="7.5" height="6.5" rx="1" fill="#60A5FA" stroke="{C['blue_d']}" stroke-width="0.45"/>
    <rect x="215" y="39" width="7.5" height="6.5" rx="1" fill="#2563EB" stroke="{C['blue_d']}" stroke-width="0.45"/>
    <rect x="224.5" y="39" width="7.5" height="6.5" rx="1" fill="#3B82F6" stroke="{C['blue_d']}" stroke-width="0.45"/>
    <rect x="234" y="39" width="7.5" height="6.5" rx="1" fill="#93C5FD" stroke="{C['blue_d']}" stroke-width="0.45"/>
    <rect x="243.5" y="39" width="7.5" height="6.5" rx="1" fill="#DBEAFE" stroke="{C['blue_d']}" stroke-width="0.45"/>
    <!-- Attention lines -->
    <line x1="199.7" y1="45.5" x2="228.2" y2="61" stroke="{C['blue_m']}" stroke-width="0.45"/>
    <line x1="209.2" y1="45.5" x2="228.2" y2="61" stroke="{C['blue_d']}" stroke-width="0.65"/>
    <line x1="218.7" y1="45.5" x2="228.2" y2="61" stroke="{C['blue_d']}" stroke-width="1.0"/>
    <line x1="228.2" y1="45.5" x2="228.2" y2="61" stroke="{C['blue_d']}" stroke-width="0.8"/>
    <line x1="237.7" y1="45.5" x2="228.2" y2="61" stroke="{C['blue_m']}" stroke-width="0.5"/>
    <line x1="247.2" y1="45.5" x2="228.2" y2="61" stroke="{C['blue_m']}" stroke-width="0.4"/>
    <!-- Query tokens -->
    <rect x="196" y="61" width="7.5" height="6.5" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.45"/>
    <rect x="205.5" y="61" width="7.5" height="6.5" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.45"/>
    <rect x="215" y="61" width="7.5" height="6.5" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.45"/>
    <rect x="224.5" y="61" width="7.5" height="6.5" rx="1" fill="#FFFFFF" stroke="{C['blue_d']}" stroke-width="0.9"/>
    <rect x="234" y="61" width="7.5" height="6.5" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.45"/>
    <rect x="243.5" y="61" width="7.5" height="6.5" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.45"/>

    <!-- Global Track Outputs (Pure visual peaks, 1-word labels) -->
    <text x="128" y="88" font-size="6.0" font-weight="bold" fill="{C['blue_d']}">APA</text>
    <polygon points="{signal_poly(154, 90, 102, [(0.26,0.95,0.035),(0.74,0.52,0.04)], 8.5)}" fill="{C['blue_d']}" opacity="0.75"/>
    <text x="128" y="102" font-size="6.0" font-weight="bold" fill="{C['teal_d']}">126-RBP</text>
    <polygon points="{signal_poly(154, 104, 102, [(0.16,0.65,0.05),(0.30,0.92,0.04),(0.65,0.75,0.05),(0.84,0.58,0.04)], 8.0)}" fill="{C['teal_d']}" opacity="0.75"/>
  </g>

  <!-- Middle Branch: 1-bp Dilated Cis-Encoder -->
  <g id="n:local_cis" data-kind="node">
    <rect x="128" y="114" width="129" height="32" rx="3" fill="{C['viol_l']}" stroke="{C['viol_d']}" stroke-width="0.6"/>
    <text x="134" y="124" font-size="6.2" font-weight="bold" fill="{C['viol_d']}">1-bp Cis-Encoder</text>
    <rect x="134" y="129" width="16" height="11" rx="1.5" fill="#FFFFFF" stroke="{C['viol_d']}" stroke-width="0.5"/>
    <text x="142" y="136.5" font-size="5.8" fill="{C['viol_d']}" text-anchor="middle">d1</text>
    <rect x="154" y="129" width="16" height="11" rx="1.5" fill="#FFFFFF" stroke="{C['viol_d']}" stroke-width="0.5"/>
    <text x="162" y="136.5" font-size="5.8" fill="{C['viol_d']}" text-anchor="middle">d2</text>
    <rect x="174" y="129" width="16" height="11" rx="1.5" fill="{C['viol_m']}" stroke="{C['viol_d']}" stroke-width="0.5"/>
    <text x="182" y="136.5" font-size="5.8" fill="#FFFFFF" text-anchor="middle">d4</text>
    <rect x="194" y="129" width="16" height="11" rx="1.5" fill="{C['viol_d']}" stroke="{C['viol_d']}" stroke-width="0.5"/>
    <text x="202" y="136.5" font-size="5.8" fill="#FFFFFF" text-anchor="middle">d8</text>
    <!-- 4 pooled circles -->
    <circle cx="223" cy="134.5" r="3.2" fill="#FFFFFF" stroke="{C['viol_d']}" stroke-width="0.6"/>
    <circle cx="232" cy="134.5" r="3.2" fill="{C['viol_m']}" stroke="{C['viol_d']}" stroke-width="0.6"/>
    <circle cx="241" cy="134.5" r="3.2" fill="{C['viol_d']}" stroke="{C['viol_d']}" stroke-width="0.6"/>
    <circle cx="250" cy="134.5" r="3.2" fill="#FFFFFF" stroke="{C['viol_d']}" stroke-width="0.6"/>
  </g>

  <!-- Bottom Branch: GTEx FiLM -->
  <g id="n:film_mlp" data-kind="node">
    <rect x="128" y="155" width="129" height="24" rx="3" fill="{C['ambr_l']}" stroke="{C['ambr_d']}" stroke-width="0.6"/>
    <text x="192.5" y="169.5" font-size="6.4" font-weight="bold" fill="#92400E" text-anchor="middle">GTEx FiLM   (γ, β)</text>
  </g>

  <!-- Right Column of (b): Competitive PAS Site Transformer -> Predicted PAU -->
  <g id="n:comp_pas" data-kind="node">
    <rect x="276" y="25" width="68" height="86" rx="3.5" fill="#F5F3FF" stroke="{C['viol_d']}" stroke-width="0.7"/>
    <text x="310" y="36" font-size="6.3" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Competitive</text>
    <text x="310" y="44.5" font-size="6.3" font-weight="bold" fill="{C['ink']}" text-anchor="middle">PAS (3× SA)</text>
    <!-- Token circles + all-to-all competition arcs -->
    <path d="M 288 70 Q 299 54 310 70" fill="none" stroke="{C['viol_d']}" stroke-width="0.75"/>
    <path d="M 288 70 Q 310 48 332 70" fill="none" stroke="{C['viol_d']}" stroke-width="0.75"/>
    <path d="M 310 70 Q 321 54 332 70" fill="none" stroke="{C['viol_d']}" stroke-width="0.75"/>
    <circle cx="288" cy="73" r="5.0" fill="{C['rose_l']}" stroke="{C['rose_d']}" stroke-width="0.7"/>
    <text x="288" y="75.1" font-size="5.6" font-weight="bold" fill="{C['rose_d']}" text-anchor="middle">P1</text>
    <circle cx="310" cy="73" r="5.0" fill="{C['viol_l']}" stroke="{C['viol_d']}" stroke-width="0.7"/>
    <text x="310" y="75.1" font-size="5.6" font-weight="bold" fill="{C['viol_d']}" text-anchor="middle">P2</text>
    <circle cx="332" cy="73" r="5.0" fill="{C['grn_l']}" stroke="{C['grn_d']}" stroke-width="0.7"/>
    <text x="332" y="75.1" font-size="5.6" font-weight="bold" fill="{C['grn_d']}" text-anchor="middle">PK</text>
    <!-- FiLM badge inside bottom -->
    <rect x="284" y="88" width="52" height="14" rx="2" fill="{C['ambr_l']}" stroke="{C['ambr_d']}" stroke-width="0.5"/>
    <text x="310" y="97.2" font-size="6.0" font-weight="bold" fill="#92400E" text-anchor="middle">FiLM (γ, β)</text>
  </g>

  {fat_arrow_d(310, 114, 15, sw=6, hl=5.5, hw=11, fill="#DBEAFE")}

  <!-- Predicted PAU Histogram -->
  <g id="n:pau_out" data-kind="node">
    <text x="310" y="139" font-size="6.5" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Predicted PAU</text>
    <line x1="281" y1="173" x2="339" y2="173" stroke="{C['ink']}" stroke-width="0.6"/>
    <rect x="286" y="147" width="12" height="26" rx="1" fill="{C['rose_m']}" stroke="{C['rose_d']}" stroke-width="0.5"/>
    <rect x="304" y="163" width="12" height="10" rx="1" fill="{C['viol_m']}" stroke="{C['viol_d']}" stroke-width="0.5"/>
    <rect x="322" y="155" width="12" height="18" rx="1" fill="{C['grn_m']}" stroke="{C['grn_d']}" stroke-width="0.5"/>
    <text x="292" y="182" font-size="6.0" fill="{C['muted']}" text-anchor="middle">P1</text>
    <text x="310" y="182" font-size="6.0" fill="{C['muted']}" text-anchor="middle">P2</text>
    <text x="328" y="182" font-size="6.0" fill="{C['muted']}" text-anchor="middle">PK</text>
    <text x="310" y="195" font-size="6.5" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">r = 0.922 – 0.941</text>
  </g>

  <!-- ======================================================================= -->
  <!-- (c) STERIC-BLOCKING ASO MECHANISM + CHEMGT MOLECULAR GRAPH              -->
  <!-- ======================================================================= -->
  {fat_arrow_r(346, 62, 16, sh=6, hl=6, hh=11, fill="#D1FAE5")}

  <!-- Steric-Blocking ASO Duplex Cartoon -->
  <g id="n:aso_mech" data-kind="node">
    <!-- mRNA backbone -->
    <line x1="364" y1="48" x2="494" y2="48" stroke="{C['ink']}" stroke-width="1.2"/>
    <text x="364" y="43" font-size="6.0" fill="{C['muted']}">5'</text>
    <text x="494" y="43" font-size="6.0" fill="{C['muted']}" text-anchor="end">3'</text>
    <!-- Displaced RBP oval -->
    <ellipse cx="429" cy="34" rx="22" ry="7.5" fill="{C['rose_l']}" stroke="{C['rose_d']}" stroke-width="0.65" stroke-dasharray="2,1.2"/>
    <text x="429" y="36.2" font-size="6.0" font-weight="bold" fill="{C['rose_d']}" text-anchor="middle">RBP ×</text>
    <!-- 20-nt 2'-MOE ASO duplex -->
    <rect x="398" y="53" width="62" height="10" rx="2" fill="{C['grn_l']}" stroke="{C['grn_d']}" stroke-width="0.75"/>
    <text x="429" y="60.1" font-size="6.0" font-weight="bold" fill="{C['grn_d']}" text-anchor="middle">2'-MOE ASO</text>
    <!-- Base-pairing rungs -->
    <line x1="405" y1="48.5" x2="405" y2="53" stroke="{C['grn_d']}" stroke-width="0.6"/>
    <line x1="414" y1="48.5" x2="414" y2="53" stroke="{C['grn_d']}" stroke-width="0.6"/>
    <line x1="423" y1="48.5" x2="423" y2="53" stroke="{C['grn_d']}" stroke-width="0.6"/>
    <line x1="432" y1="48.5" x2="432" y2="53" stroke="{C['grn_d']}" stroke-width="0.6"/>
    <line x1="441" y1="48.5" x2="441" y2="53" stroke="{C['grn_d']}" stroke-width="0.6"/>
    <line x1="450" y1="48.5" x2="450" y2="53" stroke="{C['grn_d']}" stroke-width="0.6"/>

    <!-- WT -> +ASO Rescue Bars -->
    <text x="364" y="81" font-size="6.0" font-weight="bold" fill="{C['muted']}">WT</text>
    <rect x="386" y="75" width="46" height="7" rx="1.2" fill="{C['rose_m']}"/>
    <rect x="434" y="75" width="16" height="7" rx="1.2" fill="{C['grn_m']}"/>
    <text x="454" y="81" font-size="6.0" fill="{C['rose_d']}">Short</text>

    <text x="364" y="95" font-size="6.0" font-weight="bold" fill="{C['grn_d']}">+ASO</text>
    <rect x="386" y="89" width="12" height="7" rx="1.2" fill="{C['rose_l']}" stroke="{C['rose_d']}" stroke-width="0.5"/>
    <rect x="400" y="89" width="50" height="7" rx="1.2" fill="{C['grn_d']}"/>
    <text x="454" y="95" font-size="6.0" font-weight="bold" fill="{C['grn_d']}">Rescue</text>
  </g>

  {fat_arrow_d(429, 102, 14, sw=6, hl=5.5, hw=11, fill="#DBEAFE")}

  <!-- ChemGT Molecular Graph + TLR7/8 Shield -->
  <g id="n:chemgt_graph" data-kind="node">
    <rect x="364" y="119" width="130" height="42" rx="3.5" fill="#F8FAFC" stroke="{C['blue_m']}" stroke-width="0.65"/>
    <text x="429" y="129.5" font-size="6.3" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">ChemGT  &amp;  TLR7/8 Gate</text>
    <!-- Molecular graph chain -->
    <line x1="374" y1="146" x2="430" y2="146" stroke="{C['blue_d']}" stroke-width="1.1"/>
    <circle cx="376" cy="146" r="6.2" fill="#FFFFFF" stroke="{C['blue_d']}" stroke-width="0.7"/>
    <text x="376" y="148.2" font-size="6.0" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">A</text>
    <text x="390" y="141.5" font-size="5.6" font-weight="bold" fill="{C['ambr_d']}" text-anchor="middle">PS</text>
    <circle cx="404" cy="146" r="7.2" fill="{C['viol_l']}" stroke="{C['viol_d']}" stroke-width="0.7"/>
    <text x="404" y="148.1" font-size="5.5" font-weight="bold" fill="{C['viol_d']}" text-anchor="middle">5mC</text>
    <text x="418" y="141.5" font-size="5.6" font-weight="bold" fill="{C['grn_d']}" text-anchor="middle">PO</text>
    <circle cx="431" cy="146" r="6.2" fill="#FFFFFF" stroke="{C['blue_d']}" stroke-width="0.7"/>
    <text x="431" y="148.2" font-size="6.0" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">G</text>
    <!-- TLR7/8 Stealth Shield Icon -->
    <path d="M 465 135 L 478 139 L 478 147 C 478 152 472 155 465 157 C 458 155 452 152 452 147 L 452 139 Z" fill="{C['grn_l']}" stroke="{C['grn_d']}" stroke-width="0.75"/>
    <text x="465" y="148.2" font-size="5.6" font-weight="bold" fill="{C['grn_d']}" text-anchor="middle">TLR</text>
  </g>

  {fat_arrow_d(429, 164, 13, sw=6, hl=5.5, hw=11, fill="#D1FAE5")}

  <!-- Minimal Final Output Pill -->
  <g id="n:leads_pill" data-kind="node">
    <rect x="364" y="180" width="130" height="22" rx="11" fill="{C['grn_l']}" stroke="{C['grn_d']}" stroke-width="0.8"/>
    <text x="429" y="193.3" font-size="6.5" font-weight="bold" fill="{C['grn_d']}" text-anchor="middle">IFNAR1/2 · CD40 · IKZF1 ASOs</text>
  </g>

  <!-- Clean Internal Arrows (Panel b) -->
  <g id="e:b_links" data-kind="edge">
    <path d="M 65 121 L 65 130 L 126.5 130" fill="none" stroke="{C['viol_d']}" stroke-width="0.85" marker-end="url(#av)"/>
    <line x1="257" y1="50" x2="274.5" y2="50" stroke="{C['blue_d']}" stroke-width="0.9" marker-end="url(#ab)"/>
    <path d="M 257 130 L 265 130 L 265 73 L 274.5 73" fill="none" stroke="{C['viol_d']}" stroke-width="0.85" marker-end="url(#av)"/>
    <path d="M 257 167 L 269 167 L 269 95 L 274.5 95" fill="none" stroke="{C['ambr_d']}" stroke-width="0.85" stroke-dasharray="2.2,1.2" marker-end="url(#aa)"/>
  </g>
</svg>'''

    p = OUT_DIR / "immunoaso_v8_nature_minimal.svg"
    p.write_text(svg, encoding="utf-8")
    print(f"Wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    build_svg()
