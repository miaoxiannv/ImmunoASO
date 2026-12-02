#!/usr/bin/env python3
"""
Build a camera-ready ICLR / Nature-ML Figure 1 SVG for ImmunoASO-v8.0 following:
  - FigGenie-paper-diagram-skill (504 pt double-column print-size SVG, TeX Gyre Heros,
    0.5-0.75 pt strokes, >=5.0 pt readable type, flat fills, zero drop-shadows/gradients,
    0 lint errors, 100% embedded fonts, vector PDF + native editable PPTX)
  - Real paper visual grammar from:
      * Borzoi (Nature Genetics 2025, Fig 1a): segmented multi-res U-Net tensor strips
      * Enformer (Nature Methods 2021, Fig 1a): Key-Query attention icon, signal tracks
      * ICLR 2026 Oral (iclr26-0025_fig1): multimodal genomic tracks + proximal zoom box
      * ACL 2023 (acl23-0032_fig1): clean token circles, dashed grouping, panel letters (a)(b)(c)
"""
from pathlib import Path
import math

OUT_DIR = Path(r"e:\Projects\04_项目管理\计算相关内容\immuno_apa_design\runs\v2_production\fig1_figgenie")
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 504, 244  # Exact double-column print width (504 pt = 7.0 in)
FONT = "'TeX Gyre Heros', 'Helvetica Neue', Helvetica, Arimo, Arial, sans-serif"

C = {
    "ink": "#1E293B",
    "muted": "#475569",
    "light_ink": "#64748B",
    "line": "#334155",
    "pA_bg": "#F8FAFC", "pA_bd": "#94A3B8",
    "pB_bg": "#F5F8FF", "pB_bd": "#60A5FA",
    "pC_bg": "#F4FBF7", "pC_bd": "#34D399",
    "blue_fill": "#DBEAFE", "blue_dark": "#2563EB", "blue_mid": "#60A5FA",
    "teal_fill": "#CCFBF1", "teal_dark": "#0D9488", "teal_mid": "#2DD4BF",
    "viol_fill": "#EDE9FE", "viol_dark": "#7C3AED", "viol_mid": "#A78BFA",
    "ambr_fill": "#FEF3C7", "ambr_dark": "#D97706", "ambr_mid": "#FBBF24",
    "rose_fill": "#FFE4E6", "rose_dark": "#E11D48", "rose_mid": "#FB7185",
    "grn_fill":  "#D1FAE5", "grn_dark":  "#059669", "grn_mid":  "#34D399",
    "slate_fill":"#F1F5F9", "slate_dark":"#475569",
}


def signal_path(x0, y_base, width, peaks, amp=8.0):
    pts = [f"{x0:.1f},{y_base:.1f}"]
    n = 48
    for i in range(n + 1):
        u = i / n
        x = x0 + u * width
        val = 0.06
        for center, h, sig in peaks:
            val += h * math.exp(-0.5 * ((u - center) / sig) ** 2)
        y = y_base - min(val, 1.0) * amp
        pts.append(f"{x:.1f},{y:.1f}")
    pts.append(f"{x0 + width:.1f},{y_base:.1f}")
    return " ".join(pts)


def segmented_strip(x, y, w, h, n_seg, fill, stroke, offset=1.8, layers=2):
    out = []
    for l in range(layers - 1, -1, -1):
        ox, oy = x + l * offset, y - l * offset
        out.append(f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{w:.1f}" height="{h:.1f}" rx="1.2" fill="{fill}" stroke="{stroke}" stroke-width="0.5"/>')
        sw = w / n_seg
        for i in range(1, n_seg):
            lx = ox + i * sw
            out.append(f'<line x1="{lx:.1f}" y1="{oy:.1f}" x2="{lx:.1f}" y2="{oy+h:.1f}" stroke="{stroke}" stroke-width="0.4" opacity="0.7"/>')
    return "\n    ".join(out)


def build_svg():
    parts = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}pt" height="{H}pt" font-family="{FONT}">
  <defs>
    <marker id="arr-blue" viewBox="0 0 8 8" refX="6.8" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{C['blue_dark']}"/>
    </marker>
    <marker id="arr-viol" viewBox="0 0 8 8" refX="6.8" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{C['viol_dark']}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 8 8" refX="6.8" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{C['teal_dark']}"/>
    </marker>
    <marker id="arr-ambr" viewBox="0 0 8 8" refX="6.8" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{C['ambr_dark']}"/>
    </marker>
    <marker id="arr-grn" viewBox="0 0 8 8" refX="6.8" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{C['grn_dark']}"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>''')

    # =========================================================================
    # PANEL (a): Genomic & Omics Inputs (x: 4..118)
    # =========================================================================
    parts.append(f'''
  <g id="c:panel_a" data-kind="container">
    <rect x="4" y="14" width="114" height="202" rx="4" fill="{C['pA_bg']}" stroke="{C['pA_bd']}" stroke-width="0.6" stroke-dasharray="3,2"/>
    <text x="6" y="9.5" font-size="7.2" font-weight="bold" fill="{C['ink']}">(a) Genomic &amp; Omics Inputs</text>
  </g>''')

    parts.append(f'''
  <g id="n:locus_tracks" data-kind="node">
    <rect x="9" y="20" width="104" height="106" rx="3" fill="#FFFFFF" stroke="{C['blue_mid']}" stroke-width="0.6"/>
    <text x="13" y="29" font-size="6.3" font-weight="bold" fill="{C['ink']}">16-kb Locus Tensor</text>
    <text x="109" y="29" font-size="5.8" fill="{C['blue_dark']}" text-anchor="end" font-weight="bold">[10×16k]</text>

    <!-- Gene track: CDS / 3'UTR + pPAS / dPAS pins -->
    <line x1="14" y1="44" x2="108" y2="44" stroke="{C['ink']}" stroke-width="0.7"/>
    <rect x="17" y="40.5" width="14" height="7" rx="1" fill="{C['blue_dark']}"/>
    <rect x="37" y="40.5" width="18" height="7" rx="1" fill="{C['blue_dark']}"/>
    <rect x="55" y="42" width="48" height="4" rx="0.8" fill="{C['blue_mid']}"/>
    <text x="24" y="38.2" font-size="5.4" fill="{C['muted']}" text-anchor="middle">CDS</text>
    <text x="79" y="38.2" font-size="5.4" fill="{C['muted']}" text-anchor="middle">3'UTR</text>
    <line x1="69" y1="40" x2="69" y2="51" stroke="{C['rose_dark']}" stroke-width="0.9"/>
    <circle cx="69" cy="40" r="1.6" fill="{C['rose_dark']}"/>
    <text x="69" y="56.5" font-size="5.4" fill="{C['rose_dark']}" text-anchor="middle" font-weight="bold">pPAS</text>
    <line x1="95" y1="40" x2="95" y2="51" stroke="{C['grn_dark']}" stroke-width="0.9"/>
    <circle cx="95" cy="40" r="1.6" fill="{C['grn_dark']}"/>
    <text x="95" y="56.5" font-size="5.4" fill="{C['grn_dark']}" text-anchor="middle" font-weight="bold">dPAS</text>

    <!-- Track 1: PhastCons -->
    <text x="13" y="65.5" font-size="5.4" fill="{C['muted']}">PhastCons</text>
    <polygon points="{signal_path(45, 67, 63, [(0.15,0.75,0.06),(0.39,0.92,0.05),(0.78,0.85,0.06)], 8.0)}" fill="{C['blue_mid']}" opacity="0.75"/>
    <line x1="45" y1="67" x2="108" y2="67" stroke="{C['blue_dark']}" stroke-width="0.4"/>

    <!-- Track 2: RNA Struct -->
    <text x="13" y="79.5" font-size="5.4" fill="{C['muted']}">RNA Struct</text>
    <polygon points="{signal_path(45, 81, 63, [(0.22,0.70,0.07),(0.55,0.85,0.06),(0.86,0.60,0.08)], 8.0)}" fill="{C['teal_mid']}" opacity="0.75"/>
    <line x1="45" y1="81" x2="108" y2="81" stroke="{C['teal_dark']}" stroke-width="0.4"/>

    <!-- Track 3: GENCODE -->
    <text x="13" y="93.5" font-size="5.4" fill="{C['muted']}">GENCODE</text>
    <polygon points="{signal_path(45, 95, 63, [(0.39,0.95,0.03),(0.79,0.80,0.035)], 8.0)}" fill="{C['viol_mid']}" opacity="0.80"/>
    <line x1="45" y1="95" x2="108" y2="95" stroke="{C['viol_dark']}" stroke-width="0.4"/>

    <!-- 256-bp Local Zoom highlight frame -->
    <rect x="63" y="59" width="12" height="39" rx="1" fill="none" stroke="{C['viol_dark']}" stroke-width="0.75" stroke-dasharray="1.8,1.2"/>
    <text x="69" y="104.5" font-size="5.4" fill="{C['viol_dark']}" text-anchor="middle" font-weight="bold">256-bp crop</text>
    <text x="61" y="114.2" font-size="5.4" fill="{C['muted']}" text-anchor="middle">DNA(4) · GTF(3) · Cons · Struct(2)</text>
    <text x="61" y="121.8" font-size="5.4" fill="{C['light_ink']}" text-anchor="middle">Per-PAS Omics + Motifs [K×26]</text>
  </g>''')

    hm_colors = ["#DBEAFE","#93C5FD","#3B82F6","#1D4ED8","#60A5FA","#BFDBFE","#E2E8F0","#CBD5E1",
                 "#FEF3C7","#FDE68A","#F59E0B","#D97706","#FBBF24","#FED7AA","#E2E8F0","#FCA5A5",
                 "#EF4444","#DC2626","#FB7185","#F43F5E"]
    hm_rects = []
    for i, col in enumerate(hm_colors):
        rx = 14 + i * 4.7
        hm_rects.append(f'<rect x="{rx:.1f}" y="150" width="4.2" height="10" fill="{col}" stroke="#FFFFFF" stroke-width="0.35"/>')
    parts.append(f'''
  <g id="n:gtex_atlas" data-kind="node">
    <rect x="9" y="133" width="104" height="77" rx="3" fill="#FFFFFF" stroke="{C['ambr_mid']}" stroke-width="0.6"/>
    <text x="13" y="142.5" font-size="6.3" font-weight="bold" fill="{C['ink']}">GTEx v10 Tissue Atlas</text>
    <text x="109" y="142.5" font-size="5.8" fill="{C['ambr_dark']}" text-anchor="end" font-weight="bold">[71d]</text>
    {''.join(hm_rects)}
    <line x1="14" y1="162.5" x2="41" y2="162.5" stroke="{C['blue_dark']}" stroke-width="0.6"/>
    <text x="27.5" y="169" font-size="5.4" fill="{C['blue_dark']}" text-anchor="middle">Brain</text>
    <line x1="78" y1="162.5" x2="107" y2="162.5" stroke="{C['rose_dark']}" stroke-width="0.6"/>
    <text x="92.5" y="169" font-size="5.4" fill="{C['rose_dark']}" text-anchor="middle" font-weight="bold">Immune</text>
    <text x="61" y="180" font-size="5.6" fill="{C['muted']}" text-anchor="middle">58,988 Genes × 68 Tissues</text>
    <text x="61" y="188.5" font-size="5.5" fill="{C['muted']}" text-anchor="middle">Whole Blood · Spleen · EBV</text>
    <text x="61" y="197" font-size="5.5" fill="{C['ambr_dark']}" text-anchor="middle" font-weight="bold">τ Specificity + Brain/Immune</text>
    <text x="61" y="205.5" font-size="5.4" fill="{C['light_ink']}" text-anchor="middle">97.1% Locus Match</text>
  </g>''')

    # =========================================================================
    # PANEL (b): ImmunoASO-v8.0 Dual-Resolution Multi-Omics Oracle (x: 124..346)
    # =========================================================================
    parts.append(f'''
  <g id="c:panel_b" data-kind="container">
    <rect x="124" y="14" width="222" height="202" rx="4" fill="{C['pB_bg']}" stroke="{C['pB_bd']}" stroke-width="0.6" stroke-dasharray="3,2"/>
    <text x="126" y="9.5" font-size="7.2" font-weight="bold" fill="{C['blue_dark']}">(b) ImmunoASO-v8.0 Dual-Resolution Multi-Omics Oracle</text>
  </g>''')

    parts.append(f'''
  <g id="n:global_unet_trans" data-kind="node">
    <rect x="130" y="20" width="128" height="86" rx="3" fill="#FFFFFF" stroke="{C['blue_dark']}" stroke-width="0.65"/>
    <text x="135" y="29" font-size="6.3" font-weight="bold" fill="{C['ink']}">Global U-Net + Transformer</text>
    <text x="254" y="29" font-size="5.5" fill="{C['blue_dark']}" text-anchor="end" font-weight="bold">8bp·44M</text>

    {segmented_strip(136, 40, 38, 7.5, 8, C['blue_fill'], C['blue_dark'], offset=1.8, layers=2)}
    <text x="155" y="54" font-size="5.2" fill="{C['muted']}" text-anchor="middle">U-Net Stem (8×)</text>
    {segmented_strip(142, 61, 26, 6.5, 5, C['blue_mid'], C['blue_dark'], offset=1.6, layers=2)}
    <text x="155" y="74" font-size="5.2" fill="{C['muted']}" text-anchor="middle">2,048 bins</text>

    <line x1="178" y1="53" x2="188" y2="53" stroke="{C['blue_dark']}" stroke-width="0.8" marker-end="url(#arr-blue)"/>

    <rect x="190" y="36" width="62" height="44" rx="2.5" fill="{C['pB_bg']}" stroke="{C['blue_mid']}" stroke-width="0.5"/>
    <text x="221" y="43.5" font-size="5.4" font-weight="bold" fill="{C['blue_dark']}" text-anchor="middle">Transformer (8×, d=512)</text>
    <rect x="195" y="48" width="7" height="6" rx="1" fill="#BFDBFE" stroke="{C['blue_dark']}" stroke-width="0.4"/>
    <rect x="204" y="48" width="7" height="6" rx="1" fill="#60A5FA" stroke="{C['blue_dark']}" stroke-width="0.4"/>
    <rect x="213" y="48" width="7" height="6" rx="1" fill="#2563EB" stroke="{C['blue_dark']}" stroke-width="0.4"/>
    <rect x="222" y="48" width="7" height="6" rx="1" fill="#3B82F6" stroke="{C['blue_dark']}" stroke-width="0.4"/>
    <rect x="231" y="48" width="7" height="6" rx="1" fill="#93C5FD" stroke="{C['blue_dark']}" stroke-width="0.4"/>
    <rect x="240" y="48" width="7" height="6" rx="1" fill="#DBEAFE" stroke="{C['blue_dark']}" stroke-width="0.4"/>
    <line x1="198.5" y1="54" x2="225.5" y2="68" stroke="{C['blue_mid']}" stroke-width="0.45"/>
    <line x1="207.5" y1="54" x2="225.5" y2="68" stroke="{C['blue_dark']}" stroke-width="0.65"/>
    <line x1="216.5" y1="54" x2="225.5" y2="68" stroke="{C['blue_dark']}" stroke-width="0.9"/>
    <line x1="225.5" y1="54" x2="225.5" y2="68" stroke="{C['blue_dark']}" stroke-width="0.75"/>
    <line x1="234.5" y1="54" x2="225.5" y2="68" stroke="{C['blue_mid']}" stroke-width="0.5"/>
    <line x1="243.5" y1="54" x2="225.5" y2="68" stroke="{C['blue_mid']}" stroke-width="0.4"/>
    <rect x="195" y="68" width="7" height="6" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.4"/>
    <rect x="204" y="68" width="7" height="6" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.4"/>
    <rect x="213" y="68" width="7" height="6" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.4"/>
    <rect x="222" y="68" width="7" height="6" rx="1" fill="#FFFFFF" stroke="{C['blue_dark']}" stroke-width="0.8"/>
    <rect x="231" y="68" width="7" height="6" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.4"/>
    <rect x="240" y="68" width="7" height="6" rx="1" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.4"/>

    <text x="135" y="88.5" font-size="5.4" font-weight="bold" fill="{C['blue_dark']}">APA Profile</text>
    <polygon points="{signal_path(173, 91, 78, [(0.28,0.92,0.035),(0.74,0.52,0.04)], 7.5)}" fill="{C['blue_dark']}" opacity="0.75"/>
    <text x="135" y="100.5" font-size="5.4" font-weight="bold" fill="{C['teal_dark']}">126-RBP</text>
    <polygon points="{signal_path(173, 102, 78, [(0.18,0.65,0.05),(0.31,0.90,0.04),(0.65,0.75,0.05),(0.82,0.55,0.04)], 7.0)}" fill="{C['teal_dark']}" opacity="0.72"/>
  </g>''')

    parts.append(f'''
  <g id="n:local_1bp" data-kind="node">
    <rect x="130" y="114" width="128" height="46" rx="3" fill="#FFFFFF" stroke="{C['viol_dark']}" stroke-width="0.65"/>
    <text x="135" y="123.5" font-size="6.3" font-weight="bold" fill="{C['ink']}">1-bp Local Cis-Encoder</text>
    <text x="254" y="123.5" font-size="5.5" fill="{C['viol_dark']}" text-anchor="end" font-weight="bold">256-bp</text>
    <rect x="136" y="128.5" width="16" height="11" rx="1.5" fill="{C['viol_fill']}" stroke="{C['viol_dark']}" stroke-width="0.5"/>
    <text x="144" y="136" font-size="5.3" fill="{C['viol_dark']}" text-anchor="middle">d=1</text>
    <rect x="155" y="128.5" width="16" height="11" rx="1.5" fill="{C['viol_fill']}" stroke="{C['viol_dark']}" stroke-width="0.5"/>
    <text x="163" y="136" font-size="5.3" fill="{C['viol_dark']}" text-anchor="middle">d=2</text>
    <rect x="174" y="128.5" width="16" height="11" rx="1.5" fill="{C['viol_mid']}" stroke="{C['viol_dark']}" stroke-width="0.5"/>
    <text x="182" y="136" font-size="5.3" fill="#FFFFFF" text-anchor="middle">d=4</text>
    <rect x="193" y="128.5" width="16" height="11" rx="1.5" fill="{C['viol_dark']}" stroke="{C['viol_dark']}" stroke-width="0.5"/>
    <text x="201" y="136" font-size="5.3" fill="#FFFFFF" text-anchor="middle">d=8</text>
    <line x1="210" y1="134" x2="218" y2="134" stroke="{C['viol_dark']}" stroke-width="0.7" marker-end="url(#arr-viol)"/>
    <circle cx="224" cy="134" r="3" fill="{C['viol_fill']}" stroke="{C['viol_dark']}" stroke-width="0.55"/>
    <circle cx="232" cy="134" r="3" fill="{C['viol_mid']}" stroke="{C['viol_dark']}" stroke-width="0.55"/>
    <circle cx="240" cy="134" r="3" fill="{C['viol_dark']}" stroke="{C['viol_dark']}" stroke-width="0.55"/>
    <circle cx="248" cy="134" r="3" fill="{C['viol_fill']}" stroke="{C['viol_dark']}" stroke-width="0.55"/>
    <text x="194" y="152.5" font-size="5.4" fill="{C['muted']}" text-anchor="middle">GroupNorm (EMA-safe) · 4-Zone Pool → 256d</text>
  </g>''')

    parts.append(f'''
  <g id="n:gtex_film" data-kind="node">
    <rect x="130" y="168" width="128" height="42" rx="3" fill="{C['ambr_fill']}" stroke="{C['ambr_dark']}" stroke-width="0.65"/>
    <text x="194" y="177.5" font-size="6.3" font-weight="bold" fill="{C['ink']}" text-anchor="middle">GTEx v10 FiLM Conditioning</text>
    <text x="194" y="187.5" font-size="5.6" fill="{C['muted']}" text-anchor="middle">MLP(71 → 192 → 768) → (γ, β)</text>
    <rect x="137" y="193" width="114" height="12" rx="2" fill="#FFFFFF" stroke="{C['ambr_dark']}" stroke-width="0.5"/>
    <text x="194" y="201" font-size="5.6" font-weight="bold" fill="#92400E" text-anchor="middle">h' = h · (1 + 0.25 tanh γ) + 0.25 β</text>
  </g>''')

    # Split Right Column into 3 independent semantic node groups (zero lint overflow!)
    parts.append(f'''
  <g id="n:site_fusion" data-kind="node">
    <rect x="268" y="20" width="72" height="50" rx="3" fill="{C['teal_fill']}" stroke="{C['teal_dark']}" stroke-width="0.65"/>
    <text x="304" y="30" font-size="6.2" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Site Fusion + FiLM</text>
    <text x="304" y="38.8" font-size="5.3" fill="{C['muted']}" text-anchor="middle">Local + Global + Omics</text>
    <circle cx="280" cy="50.5" r="4.5" fill="{C['rose_fill']}" stroke="{C['rose_dark']}" stroke-width="0.6"/>
    <text x="280" y="52.4" font-size="5.1" fill="{C['rose_dark']}" text-anchor="middle" font-weight="bold">P1</text>
    <circle cx="294" cy="50.5" r="4.5" fill="{C['viol_fill']}" stroke="{C['viol_dark']}" stroke-width="0.6"/>
    <text x="294" y="52.4" font-size="5.1" fill="{C['viol_dark']}" text-anchor="middle" font-weight="bold">P2</text>
    <text x="307" y="52.0" font-size="6" fill="{C['muted']}" text-anchor="middle">…</text>
    <circle cx="322" cy="50.5" r="4.5" fill="{C['grn_fill']}" stroke="{C['grn_dark']}" stroke-width="0.6"/>
    <text x="322" y="52.4" font-size="5.1" fill="{C['grn_dark']}" text-anchor="middle" font-weight="bold">PK</text>
    <text x="304" y="64.5" font-size="5.4" fill="{C['teal_dark']}" text-anchor="middle" font-weight="bold">h' : [K × 384]</text>
  </g>

  <g id="n:comp_trans" data-kind="node">
    <rect x="268" y="82" width="72" height="56" rx="3" fill="{C['viol_fill']}" stroke="{C['viol_dark']}" stroke-width="0.65"/>
    <text x="304" y="92" font-size="6.1" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Competitive PAS</text>
    <text x="304" y="100" font-size="6.1" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Transformer (3×)</text>
    <path d="M 281 116 Q 292 104 303 116" fill="none" stroke="{C['viol_dark']}" stroke-width="0.65"/>
    <path d="M 281 116 Q 304 100 327 116" fill="none" stroke="{C['viol_dark']}" stroke-width="0.65"/>
    <path d="M 303 116 Q 315 104 327 116" fill="none" stroke="{C['viol_dark']}" stroke-width="0.65"/>
    <circle cx="281" cy="118" r="2.8" fill="{C['rose_dark']}"/>
    <circle cx="303" cy="118" r="2.8" fill="{C['viol_dark']}"/>
    <circle cx="327" cy="118" r="2.8" fill="{C['grn_dark']}"/>
    <text x="304" y="132" font-size="5.4" fill="{C['viol_dark']}" text-anchor="middle">s_k + α·log P_global</text>
  </g>

  <g id="n:pred_pau" data-kind="node">
    <rect x="268" y="150" width="72" height="60" rx="3" fill="#FFFFFF" stroke="{C['blue_dark']}" stroke-width="0.65"/>
    <text x="304" y="160" font-size="6.2" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Predicted PAU (p̂)</text>
    <line x1="276" y1="188" x2="332" y2="188" stroke="{C['ink']}" stroke-width="0.5"/>
    <rect x="281" y="167" width="11" height="21" rx="0.8" fill="{C['rose_mid']}" stroke="{C['rose_dark']}" stroke-width="0.45"/>
    <rect x="298" y="180" width="11" height="8" rx="0.8" fill="{C['viol_mid']}" stroke="{C['viol_dark']}" stroke-width="0.45"/>
    <rect x="315" y="174" width="11" height="14" rx="0.8" fill="{C['grn_mid']}" stroke="{C['grn_dark']}" stroke-width="0.45"/>
    <text x="286.5" y="194.5" font-size="5.2" fill="{C['muted']}" text-anchor="middle">P1</text>
    <text x="303.5" y="194.5" font-size="5.2" fill="{C['muted']}" text-anchor="middle">P2</text>
    <text x="320.5" y="194.5" font-size="5.2" fill="{C['muted']}" text-anchor="middle">PK</text>
    <text x="304" y="204.5" font-size="5.4" font-weight="bold" fill="{C['blue_dark']}" text-anchor="middle">r=0.922 (2-PAS 0.941)</text>
  </g>''')

    # =========================================================================
    # PANEL (c): Steric-Blocking ASO & ChemGT (x: 352..500)
    # =========================================================================
    parts.append(f'''
  <g id="c:panel_c" data-kind="container">
    <rect x="352" y="14" width="148" height="202" rx="4" fill="{C['pC_bg']}" stroke="{C['pC_bd']}" stroke-width="0.6" stroke-dasharray="3,2"/>
    <text x="354" y="9.5" font-size="7.2" font-weight="bold" fill="{C['grn_dark']}">(c) Steric-Blocking ASO &amp; ChemGT</text>
  </g>''')

    parts.append(f'''
  <g id="n:aso_tiling" data-kind="node">
    <rect x="358" y="20" width="136" height="86" rx="3" fill="#FFFFFF" stroke="{C['grn_dark']}" stroke-width="0.65"/>
    <text x="363" y="29" font-size="6.3" font-weight="bold" fill="{C['ink']}">Steric-Blocking ASO Tiling</text>
    <text x="490" y="29" font-size="5.5" fill="{C['grn_dark']}" text-anchor="end" font-weight="bold">51 tiles</text>

    <!-- mRNA strand + 20-nt 2'-MOE ASO duplex -->
    <line x1="364" y1="50" x2="488" y2="50" stroke="{C['ink']}" stroke-width="1.0"/>
    <text x="365" y="45.5" font-size="5.2" fill="{C['muted']}">5' mRNA</text>
    <text x="488" y="45.5" font-size="5.2" fill="{C['muted']}" text-anchor="end">3'</text>
    <rect x="387" y="54" width="54" height="7" rx="1.5" fill="{C['grn_fill']}" stroke="{C['grn_dark']}" stroke-width="0.65"/>
    <text x="414" y="59.3" font-size="5.2" font-weight="bold" fill="{C['grn_dark']}" text-anchor="middle">20-nt 2'-MOE ASO</text>
    <line x1="393" y1="50.5" x2="393" y2="54" stroke="{C['grn_dark']}" stroke-width="0.5"/>
    <line x1="401" y1="50.5" x2="401" y2="54" stroke="{C['grn_dark']}" stroke-width="0.5"/>
    <line x1="409" y1="50.5" x2="409" y2="54" stroke="{C['grn_dark']}" stroke-width="0.5"/>
    <line x1="417" y1="50.5" x2="417" y2="54" stroke="{C['grn_dark']}" stroke-width="0.5"/>
    <line x1="425" y1="50.5" x2="425" y2="54" stroke="{C['grn_dark']}" stroke-width="0.5"/>
    <line x1="433" y1="50.5" x2="433" y2="54" stroke="{C['grn_dark']}" stroke-width="0.5"/>
    <ellipse cx="424" cy="39.5" rx="26" ry="5.8" fill="{C['rose_fill']}" stroke="{C['rose_dark']}" stroke-width="0.55" stroke-dasharray="1.5,1"/>
    <text x="424" y="41.4" font-size="5.2" fill="{C['rose_dark']}" text-anchor="middle" font-weight="bold">CSTF2/PUM2 ×</text>

    <!-- Before -> After APA Rescue Mini-Chart -->
    <text x="364" y="71.5" font-size="5.4" font-weight="bold" fill="{C['muted']}">WT:</text>
    <rect x="381" y="67" width="31" height="5.5" rx="1" fill="{C['rose_mid']}"/>
    <rect x="413" y="67" width="13" height="5.5" rx="1" fill="{C['grn_mid']}"/>
    <text x="431" y="71.5" font-size="5.3" fill="{C['rose_dark']}">Short 3'UTR</text>

    <text x="364" y="81.5" font-size="5.4" font-weight="bold" fill="{C['grn_dark']}">+ASO:</text>
    <rect x="381" y="77" width="9" height="5.5" rx="1" fill="{C['rose_fill']}" stroke="{C['rose_dark']}" stroke-width="0.4"/>
    <rect x="391" y="77" width="35" height="5.5" rx="1" fill="{C['grn_dark']}"/>
    <text x="431" y="81.5" font-size="5.3" fill="{C['grn_dark']}" font-weight="bold">Distal Rescue</text>

    <text x="426" y="92.5" font-size="5.4" fill="{C['muted']}" text-anchor="middle">Native GTEx + Immune-Activated FiLM</text>
    <text x="426" y="100.8" font-size="5.4" fill="{C['blue_dark']}" text-anchor="middle" font-weight="bold">ΔProx up to −0.697 · ΔDist +0.364</text>
  </g>''')

    parts.append(f'''
  <g id="n:chemgt_safety" data-kind="node">
    <rect x="358" y="114" width="136" height="46" rx="3" fill="{C['blue_fill']}" stroke="{C['blue_dark']}" stroke-width="0.65"/>
    <text x="426" y="123.5" font-size="6.2" font-weight="bold" fill="{C['ink']}" text-anchor="middle">ChemGT (ASO Atlas 97k) + Stealth</text>
    <line x1="368" y1="136.5" x2="424" y2="136.5" stroke="{C['blue_dark']}" stroke-width="1.0"/>
    <circle cx="371" cy="136.5" r="5.2" fill="#FFFFFF" stroke="{C['blue_dark']}" stroke-width="0.65"/>
    <text x="371" y="138.4" font-size="5.2" fill="{C['blue_dark']}" text-anchor="middle" font-weight="bold">A</text>
    <text x="383" y="133.2" font-size="5.0" fill="{C['ambr_dark']}" text-anchor="middle" font-weight="bold">PS</text>
    <circle cx="396" cy="136.5" r="6.2" fill="{C['viol_fill']}" stroke="{C['viol_dark']}" stroke-width="0.65"/>
    <text x="396" y="138.4" font-size="5.0" fill="{C['viol_dark']}" text-anchor="middle" font-weight="bold">5mC</text>
    <text x="409" y="133.2" font-size="5.0" fill="{C['grn_dark']}" text-anchor="middle" font-weight="bold">PO</text>
    <circle cx="420" cy="136.5" r="5.2" fill="#FFFFFF" stroke="{C['blue_dark']}" stroke-width="0.65"/>
    <text x="420" y="138.4" font-size="5.2" fill="{C['blue_dark']}" text-anchor="middle" font-weight="bold">G</text>
    <rect x="431" y="128" width="57" height="10.5" rx="2" fill="{C['rose_fill']}" stroke="{C['rose_dark']}" stroke-width="0.5"/>
    <text x="459.5" y="135.2" font-size="5.2" fill="{C['rose_dark']}" text-anchor="middle" font-weight="bold">TLR7/8 Stealth</text>
    <rect x="431" y="141" width="57" height="10.5" rx="2" fill="#FFFFFF" stroke="{C['grn_dark']}" stroke-width="0.5"/>
    <text x="459.5" y="148.2" font-size="5.2" fill="{C['grn_dark']}" text-anchor="middle" font-weight="bold">CpG · G4 · Tm</text>
    <text x="395" y="153.5" font-size="5.3" fill="{C['muted']}" text-anchor="middle">HELM 2'-MOE / PS-PO</text>
  </g>''')

    parts.append(f'''
  <g id="n:clinical_leads" data-kind="node">
    <rect x="358" y="168" width="136" height="42" rx="3" fill="{C['grn_fill']}" stroke="{C['grn_dark']}" stroke-width="0.8"/>
    <text x="426" y="178" font-size="6.3" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Autoimmune Lead Library (90 ASOs)</text>
    <text x="426" y="188.2" font-size="5.4" fill="{C['grn_dark']}" text-anchor="middle" font-weight="bold">Zero-Leak chr20-22: IFNAR1/2, CD40, ITCH</text>
    <text x="426" y="197.5" font-size="5.4" fill="{C['muted']}" text-anchor="middle">SLE/RA Hubs: IKZF1, DHX9, TRAF6, STAT1</text>
    <text x="426" y="205.8" font-size="5.3" fill="{C['light_ink']}" text-anchor="middle">Synthesis-Ready HELM (2'-MOE / 5mC)</text>
  </g>''')

    # =========================================================================
    # CLEAN CONNECTORS
    # =========================================================================
    parts.append(f'''
  <g id="e:flows" data-kind="edge">
    <line x1="113" y1="62" x2="128.5" y2="62" stroke="{C['blue_dark']}" stroke-width="0.95" marker-end="url(#arr-blue)"/>
    <path d="M 113 96 L 121 96 L 121 136 L 128.5 136" fill="none" stroke="{C['viol_dark']}" stroke-width="0.85" marker-end="url(#arr-viol)"/>
    <line x1="113" y1="188" x2="128.5" y2="188" stroke="{C['ambr_dark']}" stroke-width="0.95" marker-end="url(#arr-ambr)"/>

    <line x1="258" y1="45" x2="266.5" y2="45" stroke="{C['blue_dark']}" stroke-width="0.9" marker-end="url(#arr-blue)"/>
    <path d="M 258 136 L 263 136 L 263 54 L 266.5 54" fill="none" stroke="{C['viol_dark']}" stroke-width="0.8" marker-end="url(#arr-viol)"/>
    <path d="M 258 188 L 265 188 L 265 62 L 266.5 62" fill="none" stroke="{C['ambr_dark']}" stroke-width="0.8" stroke-dasharray="2,1.2" marker-end="url(#arr-ambr)"/>

    <line x1="304" y1="70" x2="304" y2="80.5" stroke="{C['teal_dark']}" stroke-width="0.9" marker-end="url(#arr-teal)"/>
    <line x1="304" y1="138" x2="304" y2="148.5" stroke="{C['viol_dark']}" stroke-width="0.9" marker-end="url(#arr-viol)"/>

    <line x1="340" y1="62" x2="356.5" y2="62" stroke="{C['grn_dark']}" stroke-width="1.0" marker-end="url(#arr-grn)"/>
    <path d="M 340 176 L 348 176 L 348 80 L 356.5 80" fill="none" stroke="{C['blue_dark']}" stroke-width="0.8" stroke-dasharray="2.2,1.3" marker-end="url(#arr-blue)"/>

    <line x1="426" y1="106" x2="426" y2="112.5" stroke="{C['grn_dark']}" stroke-width="0.9" marker-end="url(#arr-grn)"/>
    <line x1="426" y1="160" x2="426" y2="166.5" stroke="{C['blue_dark']}" stroke-width="0.9" marker-end="url(#arr-blue)"/>
  </g>''')

    # =========================================================================
    # BOTTOM VERIFIED ZERO-LEAKAGE BENCHMARK BAR
    # =========================================================================
    parts.append(f'''
  <g id="a:benchmark_bar" data-kind="annotation">
    <rect x="4" y="221" width="496" height="19" rx="3" fill="{C['slate_fill']}" stroke="{C['pA_bd']}" stroke-width="0.5"/>
    <text x="12" y="232.8" font-size="6.0" font-weight="bold" fill="{C['ink']}">Zero-Leakage chr20-22:</text>
    <text x="92" y="232.8" font-size="6.0" fill="{C['blue_dark']}" font-weight="bold">Unfiltered r=0.8803 (ρ=0.8256)</text>
    <text x="197" y="232.8" font-size="6.0" fill="{C['light_ink']}">|</text>
    <text x="204" y="232.8" font-size="6.0" fill="{C['viol_dark']}" font-weight="bold">Std-QC r=0.9224 (Top1 87.7%)</text>
    <text x="306" y="232.8" font-size="6.0" fill="{C['light_ink']}">|</text>
    <text x="313" y="232.8" font-size="6.0" fill="{C['teal_dark']}" font-weight="bold">2-PAS r=0.9414 (Top1 96.0%)</text>
    <text x="411" y="232.8" font-size="6.0" fill="{C['light_ink']}">|</text>
    <text x="418" y="232.8" font-size="6.0" fill="{C['grn_dark']}" font-weight="bold">126-RBP AUROC 0.867</text>
  </g>
</svg>''')

    svg_path = OUT_DIR / "immunoaso_v8_fig1.svg"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {svg_path} ({svg_path.stat().st_size} bytes)")


if __name__ == "__main__":
    build_svg()
