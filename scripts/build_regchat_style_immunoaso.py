#!/usr/bin/env python3
"""
Build a Nature Communications / Genome Biology style 3-tier (a/b/c) Full-Page Vector Overview
for ImmunoASO modeled directly on the RegChat reference architecture:
  - Panel a (Top, 3 dashed cards on soft rose tint):
      1. Biological 3'UTR APA & 2'-MOE Steric-Blocking Mechanism
      2. ImmunoASODB (3 DB cylinders: PolyASite 2.0, ENCODE eCLIP, GTEx v10/ASO Atlas -> unified DB)
      3. Multi-Modal Input Matrices (16-kb 10-ch Seq, GTEx 68-Tissue, Per-PAS Omics + Immune Tissues)
  - Panel b (Middle, full-width white dashed card with Step 1 & Step 2 framed headers):
      - Step 1: Dual-Resolution Multi-Omics Encoding (Global 16-kb U-Net+Transformer + Local 1-bp Cis
                + GTEx FiLM, flanking a clean ImmunoASO emblem)
      - Step 2: Competitive PAS & In Silico ASO Screening (PAS graph -> green Encoder trapezoid ->
                WT/+ASO shift vectors -> 3 orange Discriminators D1 ΔPAU / D2 ChemGT / D3 TLR7/8/9
                -> Pareto composite score distribution)
  - Panel c (Bottom, 3 downstream panels on soft cool-blue tint):
      1. RBP Displacement Matrix & PAS-RBP Interaction Graph
      2. Zero-Leakage chr20-22 Validation (4-Tier r = 0.880 -> 0.922 -> 0.941)
      3. Real Autoimmune Sankey / Alluvial Flow (Target -> Pathway -> Displaced RBP -> ASO Chemistry)

100% Pure Mathematical Vector SVG (504 x 516 pt) -> FigGenie embed_fonts + PDF + 4x PNG + editable PPTX.
"""
from pathlib import Path
import math

OUT_DIR = Path(r"e:\Projects\04_项目管理\计算相关内容\immuno_apa_design\runs\v2_production\fig1_regchat_style")
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 504, 516  # Full-width two-column Nature Communications / Genome Biology Figure 1
FONT = "'TeX Gyre Heros', 'Helvetica Neue', Helvetica, Arimo, Arial, sans-serif"

C = {
    "ink": "#1E293B",
    "muted": "#475569",
    "line": "#334155",
    "block_arr": "#475569",
    # Panel tints matching RegChat exactly
    "rose_bg": "#FDF7F7",
    "blue_bg": "#F4F8FC",
    "white": "#FFFFFF",
    "hdr_gray": "#94A3B8",
    "step_bd": "#9A4A3A",
    # Semantic colors
    "blue_d": "#2B5B8C", "blue_m": "#5E8BC0", "blue_l": "#C5DBF0", "blue_p": "#EAF2FA",
    "teal_d": "#1D8078", "teal_m": "#55B6AE", "teal_l": "#C6ECE8",
    "viol_d": "#6E469C", "viol_m": "#9E7CC7", "viol_l": "#E4D8F4",
    "ambr_d": "#B86E19", "ambr_m": "#E0974A", "ambr_l": "#F8DFC0",
    "rose_d": "#C43C3C", "rose_m": "#E57368", "rose_l": "#FADAD6",
    "grn_d":  "#2A8558", "grn_m":  "#6AB56E", "grn_l":  "#CDECD4",
    "org_d":  "#C96A29", "org_m":  "#E5914D", "org_l":  "#F9DEC5",
    "slate_l":"#E2E8F0", "slate_m":"#94A3B8", "slate_d":"#334155",
}


def db_cylinder(cx, cy, rx, ry, h, fill, top_fill, stroke="#334155", text="", text_color="#1E293B", sub=""):
    """Clean vector database cylinder (RegChat panel a middle style)."""
    x0, x1 = cx - rx, cx + rx
    y0, y1 = cy, cy + h
    out = [
        f'<path d="M {x0} {y0} L {x0} {y1} A {rx} {ry} 0 0 0 {x1} {y1} L {x1} {y0} Z" fill="{fill}" stroke="{stroke}" stroke-width="0.65"/>',
        f'<ellipse cx="{cx}" cy="{y0}" rx="{rx}" ry="{ry}" fill="{top_fill}" stroke="{stroke}" stroke-width="0.65"/>',
        f'<path d="M {x0} {y0+h*0.36:.1f} A {rx} {ry} 0 0 0 {x1} {y0+h*0.36:.1f}" fill="none" stroke="{stroke}" stroke-width="0.45" opacity="0.55"/>',
        f'<path d="M {x0} {y0+h*0.68:.1f} A {rx} {ry} 0 0 0 {x1} {y0+h*0.68:.1f}" fill="none" stroke="{stroke}" stroke-width="0.45" opacity="0.55"/>',
    ]
    if text:
        out.append(f'<text x="{cx}" y="{y1+ry+8.5:.1f}" font-size="6.0" font-weight="bold" fill="{text_color}" text-anchor="middle">{text}</text>')
    if sub:
        out.append(f'<text x="{cx}" y="{y1+ry+15.5:.1f}" font-size="5.4" fill="{C["muted"]}" text-anchor="middle">{sub}</text>')
    return "\n    ".join(out)


def matrix_grid(x, y, rows, cols, cell_w, cell_h, palette, pattern_seed=0, border="#334155"):
    """Crisp colored heatmap matrix grid (RegChat Input Data & Step 1 style)."""
    out = [f'<rect x="{x}" y="{y}" width="{cols*cell_w}" height="{rows*cell_h}" fill="#FFFFFF" stroke="{border}" stroke-width="0.65"/>']
    for r in range(rows):
        for c in range(cols):
            idx = (r * 3 + c * 5 + pattern_seed) % len(palette)
            col = palette[idx]
            out.append(
                f'<rect x="{x + c*cell_w + 0.4:.1f}" y="{y + r*cell_h + 0.4:.1f}" '
                f'width="{cell_w - 0.8:.1f}" height="{cell_h - 0.8:.1f}" fill="{col}" stroke="{border}" stroke-width="0.25"/>'
            )
    return "\n    ".join(out)


def mlp_trapezoid_nodes(x, y, w, h, n_in=4, n_mid=3, n_out=2, bg="#E2E8F0", node_fill="#94A3B8"):
    """RegChat Step 1 neural network trapezoid with connected circles."""
    out = [
        f'<polygon points="{x},{y} {x+w},{y+h*0.14:.1f} {x+w},{y+h*0.86:.1f} {x},{y+h}" fill="{bg}" opacity="0.55"/>'
    ]
    layers = [(x + 6, n_in), (x + w * 0.5, n_mid), (x + w - 6, n_out)]
    pts = []
    for lx, cnt in layers:
        ys = [y + h * (i + 1) / (cnt + 1) for i in range(cnt)]
        pts.append([(lx, ly) for ly in ys])
    for l in range(len(pts) - 1):
        for x1, y1 in pts[l]:
            for x2, y2 in pts[l + 1]:
                out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#64748B" stroke-width="0.4" opacity="0.65"/>')
    for layer in pts:
        for lx, ly in layer:
            out.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="2.4" fill="{node_fill}" stroke="#334155" stroke-width="0.5"/>')
    return "\n    ".join(out)


def mini_star_graph(cx, cy, r_outer=14, center_col="#E57368", node_cols=None):
    """RegChat Step 2 & Panel c miniature interaction graph."""
    if node_cols is None:
        node_cols = [C["blue_m"], C["viol_m"], C["teal_m"], C["grn_m"], C["ambr_m"], C["rose_m"], C["blue_l"], C["viol_l"]]
    out = []
    n = len(node_cols)
    for i, col in enumerate(node_cols):
        ang = 2 * math.pi * i / n - 0.3
        nx = cx + r_outer * math.cos(ang)
        ny = cy + r_outer * math.sin(ang)
        out.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#94A3B8" stroke-width="0.55"/>')
        out.append(f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="2.4" fill="{col}" stroke="#334155" stroke-width="0.35"/>')
    out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="{center_col}" stroke="#334155" stroke-width="0.5"/>')
    return "\n    ".join(out)


def sankey_ribbon(x0, y0a, y0b, x1, y1a, y1b, fill, opacity=0.45):
    """Smooth cubic Bezier alluvial/Sankey flow ribbon."""
    xm = 0.5 * (x0 + x1)
    d = (
        f"M {x0:.1f} {y0a:.1f} C {xm:.1f} {y0a:.1f}, {xm:.1f} {y1a:.1f}, {x1:.1f} {y1a:.1f} "
        f"L {x1:.1f} {y1b:.1f} C {xm:.1f} {y1b:.1f}, {xm:.1f} {y0b:.1f}, {x0:.1f} {y0b:.1f} Z"
    )
    return f'<path d="{d}" fill="{fill}" opacity="{opacity}"/>'


def down_block_arrow(cx, y0, length=12, sw=6.5, hw=13.0, hl=5.5, fill="#475569"):
    y1, y2 = y0 + length - hl, y0 + length
    pts = f"{cx-sw/2},{y0} {cx+sw/2},{y0} {cx+sw/2},{y1} {cx+hw/2},{y1} {cx},{y2} {cx-hw/2},{y1} {cx-sw/2},{y1}"
    return f'<polygon points="{pts}" fill="{fill}"/>'


def build_svg():
    # Palettes for Input Data heatmaps
    pal_seq = ["#FFFFFF", "#EBF3FA", "#BDD7EE", "#6D9BC8", "#2B5B8C", "#E4D8F4"]
    pal_gtex = ["#FFFFFF", "#FBE4D5", "#F4B183", "#D97B48", "#EBF3FA", "#6D9BC8"]
    pal_omics = ["#FFFFFF", "#E2EFDA", "#A9D08E", "#548235"]
    pal_gray = ["#F8FAFC", "#E2E8F0", "#CBD5E1", "#94A3B8", "#64748B", "#475569"]

    # Panel c: Zero-leakage chr20-22 scatter points (synthetic faithful to r=0.922 / 0.941)
    scatter_pts = [
        (0.08, 0.06, C["blue_m"]), (0.14, 0.16, C["blue_m"]), (0.20, 0.19, C["blue_m"]),
        (0.28, 0.31, C["blue_m"]), (0.35, 0.33, C["blue_m"]), (0.42, 0.45, C["blue_m"]),
        (0.50, 0.48, C["blue_m"]), (0.58, 0.61, C["blue_m"]), (0.65, 0.63, C["blue_m"]),
        (0.72, 0.75, C["blue_m"]), (0.80, 0.78, C["blue_m"]), (0.86, 0.89, C["blue_m"]),
        (0.92, 0.91, C["blue_m"]), (0.12, 0.10, C["rose_m"]), (0.24, 0.26, C["rose_m"]),
        (0.45, 0.42, C["rose_m"]), (0.68, 0.70, C["rose_m"]), (0.82, 0.85, C["rose_m"]),
        (0.95, 0.94, C["grn_m"]), (0.18, 0.21, C["grn_m"]), (0.54, 0.56, C["grn_m"]),
        (0.76, 0.74, C["grn_m"]), (0.38, 0.41, C["grn_m"]), (0.61, 0.58, C["rose_m"]),
    ]
    sc_svg = "".join(
        f'<circle cx="{196 + x*68:.1f}" cy="{490 - y*66:.1f}" r="1.8" fill="{col}" opacity="0.85"/>'
        for x, y, col in scatter_pts
    )

    # Panel c Right: Real Autoimmune Sankey Diagram (Target -> Pathway -> RBP -> ASO Chemistry)
    # 4 columns shifted cleanly left for generous right-border padding: 328, 372, 418, 464
    sankey_svg = [
        # Ribbons Target -> Pathway
        sankey_ribbon(333, 422, 434, 372, 422, 434, C["blue_m"], 0.45),
        sankey_ribbon(333, 436, 448, 372, 428, 440, C["blue_m"], 0.35),
        sankey_ribbon(333, 450, 462, 372, 444, 458, C["viol_m"], 0.45),
        sankey_ribbon(333, 464, 476, 372, 462, 476, C["teal_m"], 0.45),
        sankey_ribbon(333, 478, 490, 372, 480, 492, C["ambr_m"], 0.45),
        # Ribbons Pathway -> RBP
        sankey_ribbon(377, 422, 438, 418, 422, 438, C["blue_m"], 0.40),
        sankey_ribbon(377, 444, 458, 418, 444, 458, C["viol_m"], 0.40),
        sankey_ribbon(377, 462, 476, 418, 460, 474, C["teal_m"], 0.40),
        sankey_ribbon(377, 480, 492, 418, 476, 490, C["ambr_m"], 0.40),
        # Ribbons RBP -> ASO Chemistry
        sankey_ribbon(423, 422, 442, 464, 426, 448, C["grn_m"], 0.42),
        sankey_ribbon(423, 444, 466, 464, 448, 470, C["grn_m"], 0.38),
        sankey_ribbon(423, 468, 490, 464, 470, 490, C["teal_m"], 0.38),
        # Vertical bars (Col 1: Target)
        f'<rect x="328" y="422" width="5" height="12" rx="1" fill="{C["blue_d"]}"/>',
        f'<rect x="328" y="436" width="5" height="12" rx="1" fill="{C["blue_m"]}"/>',
        f'<rect x="328" y="450" width="5" height="12" rx="1" fill="{C["viol_d"]}"/>',
        f'<rect x="328" y="464" width="5" height="12" rx="1" fill="{C["teal_d"]}"/>',
        f'<rect x="328" y="478" width="5" height="12" rx="1" fill="{C["ambr_d"]}"/>',
        # Col 2: Pathway
        f'<rect x="372" y="422" width="5" height="18" rx="1" fill="{C["blue_m"]}"/>',
        f'<rect x="372" y="444" width="5" height="14" rx="1" fill="{C["viol_m"]}"/>',
        f'<rect x="372" y="462" width="5" height="14" rx="1" fill="{C["teal_m"]}"/>',
        f'<rect x="372" y="480" width="5" height="12" rx="1" fill="{C["ambr_m"]}"/>',
        # Col 3: Displaced RBP
        f'<rect x="418" y="422" width="5" height="20" rx="1" fill="{C["rose_m"]}"/>',
        f'<rect x="418" y="444" width="5" height="20" rx="1" fill="{C["viol_m"]}"/>',
        f'<rect x="418" y="466" width="5" height="24" rx="1" fill="{C["teal_m"]}"/>',
        # Col 4: ASO Lead Formula
        f'<rect x="464" y="426" width="5" height="36" rx="1" fill="{C["grn_d"]}"/>',
        f'<rect x="464" y="466" width="5" height="24" rx="1" fill="{C["teal_d"]}"/>',
        # Crisp Labels
        f'<text x="325" y="430" font-size="5.6" fill="{C["ink"]}" text-anchor="end">IFNAR1/2</text>',
        f'<text x="325" y="444" font-size="5.6" fill="{C["ink"]}" text-anchor="end">STAT1</text>',
        f'<text x="325" y="458" font-size="5.6" fill="{C["ink"]}" text-anchor="end">CD40</text>',
        f'<text x="325" y="472" font-size="5.6" fill="{C["ink"]}" text-anchor="end">IKZF1</text>',
        f'<text x="325" y="486" font-size="5.6" fill="{C["ink"]}" text-anchor="end">TRAF6</text>',
        f'<text x="374.5" y="433" font-size="5.3" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">IFN</text>',
        f'<text x="374.5" y="453" font-size="5.3" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">B-cell</text>',
        f'<text x="374.5" y="471" font-size="5.3" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">T-cell</text>',
        f'<text x="374.5" y="488" font-size="5.3" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">NF-κB</text>',
        f'<text x="420.5" y="434" font-size="5.3" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">CSTF2</text>',
        f'<text x="420.5" y="456" font-size="5.3" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">PABPC4</text>',
        f'<text x="420.5" y="480" font-size="5.3" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">PUM2</text>',
        f'<text x="472" y="446" font-size="5.4" font-weight="bold" fill="{C["grn_d"]}">MOE</text>',
        f'<text x="472" y="480" font-size="5.4" font-weight="bold" fill="{C["teal_d"]}">5mC</text>',
        # Column footer labels
        f'<text x="330" y="502" font-size="6.0" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">Target</text>',
        f'<text x="374" y="502" font-size="6.0" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">Axis</text>',
        f'<text x="420" y="502" font-size="6.0" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">RBP</text>',
        f'<text x="466" y="502" font-size="6.0" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">ASO</text>',
    ]

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}pt" height="{H}pt" font-family="{FONT}">
  <defs>
    <marker id="arr" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse">
      <path d="M 0.5 1.2 L 7 4 L 0.5 6.8 z" fill="#334155"/>
    </marker>
    <marker id="arr-gray" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse">
      <path d="M 0.5 1.2 L 7 4 L 0.5 6.8 z" fill="#64748B"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ======================================================================= -->
  <!-- PANEL a: Top Tier (3 dashed cards on soft warm-rose tint)               -->
  <!-- ======================================================================= -->
  <rect x="6" y="4" width="492" height="110" rx="10" fill="{C['rose_bg']}"/>
  <text x="5" y="13" font-size="10.0" font-weight="bold" fill="{C['ink']}">a</text>

  <!-- a1: Biological APA Steric-Blocking Mechanism -->
  <g id="c:a1_bio" data-kind="container">
    <rect x="13" y="8" width="142" height="101" rx="12" fill="#FFFFFF" stroke="{C['slate_d']}" stroke-width="0.75" stroke-dasharray="4,2.5"/>
    <text x="84" y="20" font-size="6.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">3'UTR APA &amp; Steric Blocking</text>

    <!-- Cell/Nuclear membrane lipid bilayer hint -->
    <path d="M 22 44 Q 84 36 146 44" fill="none" stroke="{C['blue_l']}" stroke-width="4.0" stroke-linecap="round"/>
    <path d="M 22 44 Q 84 36 146 44" fill="none" stroke="{C['blue_m']}" stroke-width="0.7" stroke-dasharray="2,2"/>

    <!-- RBP complex above mRNA -->
    <ellipse cx="64" cy="34" rx="22.5" ry="7.2" fill="{C['rose_l']}" stroke="{C['rose_d']}" stroke-width="0.65" stroke-dasharray="2,1.2"/>
    <text x="64" y="36" font-size="5.5" font-weight="bold" fill="{C['rose_d']}" text-anchor="middle">CSTF2/PUM2</text>
    <!-- Flat-head T-bar inhibition -->
    <line x1="64" y1="41.5" x2="64" y2="50.5" stroke="{C['rose_d']}" stroke-width="1.0"/>
    <line x1="59" y1="50.5" x2="69" y2="50.5" stroke="{C['rose_d']}" stroke-width="1.3"/>

    <!-- mRNA 3'UTR with pPAS & dPAS -->
    <line x1="20" y1="64" x2="148" y2="64" stroke="{C['ink']}" stroke-width="1.2"/>
    <rect x="22" y="60.5" width="22" height="7" rx="1" fill="{C['blue_m']}"/>
    <rect x="44" y="62" width="98" height="4" rx="0.8" fill="{C['blue_l']}"/>
    <!-- 2'-MOE ASO duplex -->
    <line x1="48" y1="57" x2="80" y2="57" stroke="{C['grn_d']}" stroke-width="1.4"/>
    <line x1="52" y1="57" x2="52" y2="62" stroke="{C['grn_d']}" stroke-width="0.7"/>
    <line x1="58" y1="57" x2="58" y2="62" stroke="{C['grn_d']}" stroke-width="0.7"/>
    <line x1="64" y1="57" x2="64" y2="62" stroke="{C['grn_d']}" stroke-width="0.7"/>
    <line x1="70" y1="57" x2="70" y2="62" stroke="{C['grn_d']}" stroke-width="0.7"/>
    <line x1="76" y1="57" x2="76" y2="62" stroke="{C['grn_d']}" stroke-width="0.7"/>
    <text x="116" y="55" font-size="5.8" font-weight="bold" fill="{C['grn_d']}" text-anchor="middle">2'-MOE ASO</text>

    <!-- pPAS & dPAS pins -->
    <circle cx="64" cy="64" r="2.4" fill="{C['rose_d']}"/>
    <text x="64" y="75" font-size="5.6" font-weight="bold" fill="{C['rose_d']}" text-anchor="middle">pPAS</text>
    <circle cx="122" cy="64" r="2.4" fill="{C['grn_d']}"/>
    <text x="122" y="75" font-size="5.6" font-weight="bold" fill="{C['grn_d']}" text-anchor="middle">dPAS</text>

    <!-- Distal 3'UTR rescue outcome -->
    <rect x="24" y="83" width="120" height="17" rx="8.5" fill="{C['blue_p']}" stroke="{C['blue_m']}" stroke-width="0.6"/>
    <text x="84" y="93.5" font-size="5.8" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">pPAS Block → dPAS Rescue</text>
  </g>

  <!-- a2: ImmunoASODB (3 DB cylinders -> unified black cylinder, exact RegChatDB style!) -->
  <g id="c:a2_db" data-kind="container">
    <rect x="160" y="8" width="154" height="101" rx="12" fill="#FFFFFF" stroke="{C['slate_d']}" stroke-width="0.75" stroke-dasharray="4,2.5"/>
    <rect x="169" y="10" width="136" height="15" rx="3" fill="{C['hdr_gray']}"/>
    <text x="237" y="19.8" font-size="7.2" font-weight="bold" fill="#FFFFFF" text-anchor="middle">ImmunoASODB</text>

    {db_cylinder(190, 33, 13, 3.8, 17, "#E2E8F0", "#F8FAFC", "#334155", "PolyASite", C["ink"])}
    {db_cylinder(237, 33, 13, 3.8, 17, "#8BA89B", "#B7CDC2", "#334155", "eCLIP 126", C["ink"])}
    {db_cylinder(284, 33, 13, 3.8, 17, "#475569", "#64748B", "#1E293B", "GTEx/Atlas", C["ink"])}

    <!-- Converging arrows into unified black cylinder (clear below cylinder labels) -->
    <line x1="196" y1="66" x2="224" y2="80" stroke="{C['ink']}" stroke-width="0.8" marker-end="url(#arr)"/>
    <line x1="237" y1="66" x2="237" y2="74" stroke="{C['ink']}" stroke-width="0.8" marker-end="url(#arr)"/>
    <line x1="278" y1="66" x2="250" y2="80" stroke="{C['ink']}" stroke-width="0.8" marker-end="url(#arr)"/>

    {db_cylinder(237, 79, 14, 4.0, 18, "#1E293B", "#475569", "#0F172A")}
    <text x="193" y="92" font-size="5.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">APA-RBP-</text>
    <text x="193" y="99.5" font-size="5.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">GTEx-HELM</text>
  </g>

  <!-- a3: Input Data Matrices (exact RegChat style!) -->
  <g id="c:a3_inputs" data-kind="container">
    <rect x="319" y="8" width="174" height="101" rx="12" fill="#FFFFFF" stroke="{C['slate_d']}" stroke-width="0.75" stroke-dasharray="4,2.5"/>
    <rect x="331" y="10" width="150" height="15" rx="3" fill="{C['hdr_gray']}"/>
    <text x="406" y="19.8" font-size="7.2" font-weight="bold" fill="#FFFFFF" text-anchor="middle">Input data</text>

    <text x="351" y="36" font-size="6.4" font-weight="bold" fill="{C['ink']}" text-anchor="middle">16-kb Seq</text>
    {matrix_grid(327, 39, 7, 6, 8.0, 8.0, pal_seq, 1)}

    <text x="405" y="36" font-size="6.4" font-weight="bold" fill="{C['ink']}" text-anchor="middle">GTEx v10</text>
    {matrix_grid(381, 39, 7, 6, 8.0, 8.0, pal_gtex, 2)}

    <text x="441" y="67" font-size="5.8" fill="{C['ink']}" text-anchor="middle" transform="rotate(-90 441 67)">Per-PAS Omics</text>
    {matrix_grid(448, 39, 7, 2, 8.0, 8.0, pal_omics, 3)}

    <!-- Immune tissue icons column -->
    <text x="476" y="67" font-size="5.6" fill="{C['muted']}" text-anchor="middle" transform="rotate(-90 476 67)">Immune</text>
    <circle cx="484" cy="46" r="4.2" fill="{C['rose_m']}" stroke="{C['rose_d']}" stroke-width="0.5"/>
    <circle cx="484" cy="60" r="4.2" fill="{C['viol_m']}" stroke="{C['viol_d']}" stroke-width="0.5"/>
    <circle cx="484" cy="74" r="4.2" fill="{C['teal_m']}" stroke="{C['teal_d']}" stroke-width="0.5"/>
    <circle cx="484" cy="88" r="4.2" fill="{C['grn_m']}" stroke="{C['grn_d']}" stroke-width="0.5"/>
  </g>

  <!-- Big Down Arrow a -> b -->
  {down_block_arrow(252, 113, length=16, sw=7, hw=14, hl=6, fill=C['block_arr'])}

  <!-- ======================================================================= -->
  <!-- PANEL b: Middle Core Engine (Step 1 & Step 2, exact RegChat style!)     -->
  <!-- ======================================================================= -->
  <text x="5" y="138" font-size="10.0" font-weight="bold" fill="{C['ink']}">b</text>
  <rect x="13" y="129" width="480" height="254" rx="18" fill="#FFFFFF" stroke="{C['slate_d']}" stroke-width="0.85" stroke-dasharray="4.5,2.5"/>

  <!-- Step 1 Header (brown framed pill) -->
  <rect x="28" y="136" width="142" height="14" rx="1.5" fill="#FFFFFF" stroke="{C['step_bd']}" stroke-width="0.7"/>
  <text x="99" y="145.2" font-size="6.6" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Step 1: Multi-Omics Encoding</text>

  <!-- Step 1 Top Sub-branch: Global 16-kb U-Net + Transformer -->
  <g id="n:step1_global" data-kind="node">
    <text x="23" y="192" font-size="6.4" font-weight="bold" fill="{C['ink']}" text-anchor="middle" transform="rotate(-90 23 192)">Global 16-kb</text>
    <text x="33" y="177" font-size="5.6" fill="{C['muted']}" text-anchor="middle">DNA</text>
    {matrix_grid(41, 168, 2, 4, 8.0, 7.0, pal_seq, 0)}
    <text x="33" y="198" font-size="5.6" fill="{C['muted']}" text-anchor="middle">Struct</text>
    {matrix_grid(41, 188, 2, 4, 8.0, 7.0, pal_omics, 2)}

    <line x1="75" y1="175" x2="86" y2="175" stroke="{C['ink']}" stroke-width="0.7" marker-end="url(#arr)"/>
    <line x1="75" y1="195" x2="86" y2="195" stroke="{C['ink']}" stroke-width="0.7" marker-end="url(#arr)"/>

    {mlp_trapezoid_nodes(89, 162, 34, 46, 4, 3, 2, C['blue_l'], C['blue_m'])}
    <text x="106" y="159" font-size="5.8" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">U-Net + Trans 8×</text>

    <line x1="125" y1="185" x2="136" y2="185" stroke="{C['ink']}" stroke-width="0.7" marker-end="url(#arr)"/>
    {matrix_grid(139, 164, 6, 1, 7.5, 7.0, pal_seq, 1)}
    <text x="155" y="185" font-size="5.8" fill="{C['ink']}" text-anchor="middle" transform="rotate(-90 155 185)">APA + 126-RBP</text>
  </g>

  <!-- Center ImmunoASO Emblem (RegChat centerpiece aesthetic!) -->
  <g id="n:logo_center" data-kind="node">
    <text x="95" y="237" font-size="10.0" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">ImmunoASO</text>
    <!-- Colorful flowing multi-strand RNA/ASO waves -->
    <path d="M 60 250 C 76 244, 88 256, 104 250 C 116 246, 124 252, 132 248" fill="none" stroke="{C['rose_m']}" stroke-width="1.6" stroke-linecap="round"/>
    <path d="M 60 256 C 76 250, 88 262, 104 256 C 116 252, 124 258, 132 254" fill="none" stroke="{C['blue_m']}" stroke-width="1.6" stroke-linecap="round"/>
    <path d="M 60 262 C 76 256, 88 268, 104 262 C 116 258, 124 264, 132 260" fill="none" stroke="{C['grn_m']}" stroke-width="1.6" stroke-linecap="round"/>
    <circle cx="60" cy="250" r="2.2" fill="{C['rose_d']}"/>
    <circle cx="60" cy="256" r="2.2" fill="{C['blue_d']}"/>
    <circle cx="60" cy="262" r="2.2" fill="{C['grn_d']}"/>
    <text x="95" y="274" font-size="5.6" fill="{C['muted']}" text-anchor="middle">Dual-Res · Multi-Omics</text>
  </g>

  <!-- Step 1 Bottom Sub-branch: Local 1-bp Cis + GTEx FiLM -->
  <g id="n:step1_local" data-kind="node">
    <text x="23" y="325" font-size="6.4" font-weight="bold" fill="{C['ink']}" text-anchor="middle" transform="rotate(-90 23 325)">Local + FiLM</text>
    <text x="33" y="309" font-size="5.6" fill="{C['muted']}" text-anchor="middle">256bp</text>
    {matrix_grid(41, 300, 2, 4, 8.0, 7.0, pal_seq, 3)}
    <text x="33" y="330" font-size="5.6" fill="{C['muted']}" text-anchor="middle">GTEx</text>
    {matrix_grid(41, 320, 2, 4, 8.0, 7.0, pal_gtex, 1)}

    <line x1="75" y1="307" x2="86" y2="307" stroke="{C['ink']}" stroke-width="0.7" marker-end="url(#arr)"/>
    <line x1="75" y1="327" x2="86" y2="327" stroke="{C['ink']}" stroke-width="0.7" marker-end="url(#arr)"/>

    {mlp_trapezoid_nodes(89, 294, 34, 46, 4, 3, 2, C['ambr_l'], C['ambr_m'])}
    <text x="106" y="350" font-size="5.8" font-weight="bold" fill="{C['ambr_d']}" text-anchor="middle">1-bp Cis + FiLM</text>

    <line x1="125" y1="317" x2="136" y2="317" stroke="{C['ink']}" stroke-width="0.7" marker-end="url(#arr)"/>
    {matrix_grid(139, 296, 6, 1, 7.5, 7.0, pal_gtex, 2)}
    <text x="155" y="317" font-size="5.8" fill="{C['ink']}" text-anchor="middle" transform="rotate(-90 155 317)">Site Tokens h'</text>
  </g>

  <!-- Step 2 Header (brown framed pill) -->
  <rect x="225" y="136" width="186" height="14" rx="1.5" fill="#FFFFFF" stroke="{C['step_bd']}" stroke-width="0.7"/>
  <text x="318" y="145.2" font-size="6.6" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Step 2: Competitive PAS &amp; ASO Screening</text>

  <!-- Step 2 Left: 3 Multi-Context PAS Competition Graphs (WT Native, +ASO Native, +ASO Immune FiLM) -->
  <g id="n:step2_graphs" data-kind="node">
    <!-- Row 1: WT Native -->
    <text x="195" y="164" font-size="6.0" font-weight="bold" fill="{C['ink']}" text-anchor="middle">G_WT (Native)</text>
    {mini_star_graph(212, 184, 14, C['rose_m'])}
    <line x1="229" y1="184" x2="245" y2="184" stroke="{C['slate_m']}" stroke-width="0.8" marker-end="url(#arr-gray)"/>
    <rect x="248" y="166" width="15" height="36" rx="2" fill="{C['slate_l']}" stroke="{C['slate_d']}" stroke-width="0.6"/>
    <text x="255.5" y="184" font-size="5.6" font-weight="bold" fill="{C['ink']}" text-anchor="middle" transform="rotate(-90 255.5 184)">PAS-Attn</text>
    <!-- Token columns -->
    {matrix_grid(274, 168, 5, 1, 5.5, 6.0, pal_seq, 0)}
    {matrix_grid(282, 168, 5, 1, 5.5, 6.0, pal_gtex, 1)}
    {matrix_grid(290, 168, 5, 1, 5.5, 6.0, pal_omics, 2)}
    <text x="285" y="164" font-size="5.6" font-style="italic" fill="{C['ink']}" text-anchor="middle">P1  P2  PK</text>

    <!-- Row 2: +ASO Native FiLM -->
    <text x="184" y="242" font-size="6.0" font-weight="bold" fill="{C['blue_d']}" text-anchor="middle">G_ASO</text>
    <text x="184" y="249.5" font-size="5.2" fill="{C['muted']}" text-anchor="middle">(Native)</text>
    {mini_star_graph(212, 244, 14, C['blue_m'])}
    <line x1="229" y1="244" x2="254" y2="244" stroke="{C['slate_m']}" stroke-width="0.8" marker-end="url(#arr-gray)"/>
    <text x="242" y="239" font-size="5.5" fill="{C['muted']}" text-anchor="middle">Tiling 1</text>
    {matrix_grid(257, 229, 5, 1, 6.0, 6.0, pal_seq, 2)}

    <!-- Row 3: +ASO Immune FiLM -->
    <text x="184" y="295" font-size="6.0" font-weight="bold" fill="{C['grn_d']}" text-anchor="middle">G_ASO</text>
    <text x="184" y="302.5" font-size="5.2" fill="{C['muted']}" text-anchor="middle">(Immune)</text>
    {mini_star_graph(212, 297, 14, C['grn_m'])}
    <line x1="229" y1="297" x2="254" y2="297" stroke="{C['slate_m']}" stroke-width="0.8" marker-end="url(#arr-gray)"/>
    <text x="242" y="292" font-size="5.5" fill="{C['muted']}" text-anchor="middle">Tiling 2</text>
    {matrix_grid(257, 282, 5, 1, 6.0, 6.0, pal_omics, 1)}

    <!-- Row 4: Background / Null ASO -->
    <text x="184" y="348" font-size="6.0" font-weight="bold" fill="{C['muted']}" text-anchor="middle">G_Null</text>
    <text x="184" y="355.5" font-size="5.2" fill="{C['muted']}" text-anchor="middle">(Ctrl)</text>
    {mini_star_graph(212, 350, 14, C['slate_m'])}
    <line x1="229" y1="350" x2="254" y2="350" stroke="{C['slate_m']}" stroke-width="0.8" marker-end="url(#arr-gray)"/>
    <text x="242" y="345" font-size="5.5" fill="{C['muted']}" text-anchor="middle">Null</text>
    {matrix_grid(257, 335, 5, 1, 6.0, 6.0, pal_gray, 0)}
  </g>

  <!-- Step 2 Middle: Green PAS Transformer 3x Encoder Trapezoid (RegChat iconic green Encoder!) -->
  <g id="n:step2_encoder" data-kind="node">
    <line x1="298" y1="184" x2="313" y2="184" stroke="{C['slate_m']}" stroke-width="0.8" marker-end="url(#arr-gray)"/>
    <polygon points="315,158 336,166 336,204 315,212" fill="{C['grn_m']}" stroke="{C['grn_d']}" stroke-width="0.7"/>
    <text x="325.5" y="185" font-size="6.4" font-weight="bold" fill="#FFFFFF" text-anchor="middle" transform="rotate(-90 325.5 185)">PAS-Trans</text>

    <!-- Routed lines from Tiling 1, 2, Null up into PAS-Trans -->
    <path d="M 263 244 L 325 244 L 325 212" fill="none" stroke="{C['slate_m']}" stroke-width="0.75"/>
    <path d="M 263 297 L 331 297 L 331 208" fill="none" stroke="{C['slate_m']}" stroke-width="0.75"/>
    <path d="M 263 350 L 348 350 L 348 369 L 463 369 L 463 348" fill="none" stroke="{C['slate_m']}" stroke-width="0.7" marker-end="url(#arr-gray)"/>
    <text x="292" y="346" font-size="5.5" fill="{C['muted']}" text-anchor="middle">background</text>

    <!-- Output PAU representation + Head C -->
    <line x1="336" y1="184" x2="352" y2="184" stroke="{C['slate_m']}" stroke-width="0.8" marker-end="url(#arr-gray)"/>
    {matrix_grid(354, 170, 5, 1, 5.5, 5.5, pal_seq, 0)}
    {matrix_grid(362, 170, 5, 1, 5.5, 5.5, pal_gtex, 1)}
    <text x="361" y="166" font-size="5.5" fill="{C['ink']}" text-anchor="middle">p̂_WT / p̂_ASO</text>

    <line x1="370" y1="184" x2="389" y2="184" stroke="{C['slate_m']}" stroke-width="0.8" marker-end="url(#arr-gray)"/>
    <rect x="392" y="173" width="26" height="22" rx="2.5" fill="{C['blue_m']}" stroke="{C['blue_d']}" stroke-width="0.65"/>
    <text x="405" y="186.5" font-size="7.5" font-weight="bold" fill="#FFFFFF" text-anchor="middle">PAU</text>
    <line x1="418" y1="184" x2="434" y2="184" stroke="{C['slate_m']}" stroke-width="0.8" marker-end="url(#arr-gray)"/>
    <text x="462" y="177" font-size="5.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Rescue ΔPAU</text>
    <rect x="441" y="181" width="12" height="6" rx="1" fill="{C['rose_m']}"/>
    <rect x="454" y="181" width="28" height="6" rx="1" fill="{C['grn_m']}"/>
  </g>

  <!-- Step 2 Right: 3 Orange Scoring Discriminators (D1 ΔPAU, D2 ChemGT, D3 TLR7/8/9) + Score Curve -->
  <g id="n:step2_disc" data-kind="node">
    <!-- D1: ΔPAU Rescue -->
    <path d="M 358 198 L 392 232" fill="none" stroke="{C['slate_m']}" stroke-width="0.7" stroke-dasharray="2.5,1.5" marker-end="url(#arr-gray)"/>
    <polygon points="394,218 416,225 416,249 394,256" fill="{C['org_m']}" stroke="{C['org_d']}" stroke-width="0.65"/>
    <text x="405" y="235" font-size="6.4" font-weight="bold" fill="#FFFFFF" text-anchor="middle">D1</text>
    <text x="405" y="243" font-size="5.2" fill="#FFFFFF" text-anchor="middle">ΔPAU</text>
    <line x1="416" y1="232" x2="432" y2="232" stroke="{C['ink']}" stroke-width="0.65" marker-end="url(#arr)"/>
    <text x="438" y="234" font-size="6.5" font-weight="bold" fill="{C['grn_d']}">+</text>
    <line x1="416" y1="242" x2="432" y2="242" stroke="{C['ink']}" stroke-width="0.65" marker-end="url(#arr)"/>
    <text x="438" y="244" font-size="6.5" font-weight="bold" fill="{C['rose_d']}">−</text>

    <!-- D2: ChemGT -->
    <path d="M 358 198 L 392 282" fill="none" stroke="{C['slate_m']}" stroke-width="0.7" stroke-dasharray="2.5,1.5" marker-end="url(#arr-gray)"/>
    <polygon points="394,268 416,275 416,299 394,306" fill="{C['org_m']}" stroke="{C['org_d']}" stroke-width="0.65"/>
    <text x="405" y="285" font-size="6.4" font-weight="bold" fill="#FFFFFF" text-anchor="middle">D2</text>
    <text x="405" y="293" font-size="5.0" fill="#FFFFFF" text-anchor="middle">ChemGT</text>
    <line x1="416" y1="282" x2="432" y2="282" stroke="{C['ink']}" stroke-width="0.65" marker-end="url(#arr)"/>
    <text x="438" y="284" font-size="6.5" font-weight="bold" fill="{C['grn_d']}">+</text>
    <line x1="416" y1="292" x2="432" y2="292" stroke="{C['ink']}" stroke-width="0.65" marker-end="url(#arr)"/>
    <text x="438" y="294" font-size="6.5" font-weight="bold" fill="{C['rose_d']}">−</text>

    <!-- D3: TLR7/8/9 Stealth -->
    <path d="M 358 198 L 392 332" fill="none" stroke="{C['slate_m']}" stroke-width="0.7" stroke-dasharray="2.5,1.5" marker-end="url(#arr-gray)"/>
    <polygon points="394,318 416,325 416,349 394,356" fill="{C['org_m']}" stroke="{C['org_d']}" stroke-width="0.65"/>
    <text x="405" y="335" font-size="6.4" font-weight="bold" fill="#FFFFFF" text-anchor="middle">D3</text>
    <text x="405" y="343" font-size="5.0" fill="#FFFFFF" text-anchor="middle">TLR7/8/9</text>
    <line x1="416" y1="332" x2="432" y2="332" stroke="{C['ink']}" stroke-width="0.65" marker-end="url(#arr)"/>
    <text x="438" y="334" font-size="6.5" font-weight="bold" fill="{C['grn_d']}">+</text>
    <line x1="416" y1="342" x2="432" y2="342" stroke="{C['ink']}" stroke-width="0.65" marker-end="url(#arr)"/>
    <text x="438" y="344" font-size="6.5" font-weight="bold" fill="{C['rose_d']}">−</text>

    <!-- Vertical Composite Score Distribution Curve (RegChat P-value bell curve!) -->
    <line x1="455" y1="252" x2="455" y2="352" stroke="{C['slate_m']}" stroke-width="0.65" stroke-dasharray="2,1.5"/>
    <path d="M 455 256 C 457 278, 484 292, 484 304 C 484 316, 458 330, 455 348" fill="none" stroke="{C['viol_d']}" stroke-width="1.0"/>
    <rect x="455" y="331" width="12" height="14" fill="none" stroke="{C['rose_d']}" stroke-width="0.7"/>
    <text x="466" y="302" font-size="5.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle" transform="rotate(90 466 302)">Lead Gate</text>
  </g>

  <!-- Big Down Arrow b -> c -->
  {down_block_arrow(252, 384, length=16, sw=7, hw=14, hl=6, fill=C['block_arr'])}

  <!-- ======================================================================= -->
  <!-- PANEL c: Bottom Tier (3 Downstream Analysis & Sankey Panels)            -->
  <!-- ======================================================================= -->
  <text x="5" y="408" font-size="10.0" font-weight="bold" fill="{C['ink']}">c</text>
  <rect x="13" y="401" width="480" height="110" rx="14" fill="{C['blue_bg']}" stroke="{C['slate_d']}" stroke-width="0.75" stroke-dasharray="4,2.5"/>

  <!-- c1: RBP Displacement Strength & Network -->
  <g id="n:c1_rbp" data-kind="node">
    <text x="90" y="414" font-size="6.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">RBP displacement / ΔPAU</text>
    {matrix_grid(32, 422, 6, 5, 11.0, 11.0, pal_gray, 1)}
    <text x="24" y="455" font-size="6.0" fill="{C['ink']}" text-anchor="middle" transform="rotate(-90 24 455)">Loci</text>
    <text x="59.5" y="499" font-size="6.0" fill="{C['ink']}" text-anchor="middle">126 RBPs</text>

    {mini_star_graph(128, 455, 22, C['rose_m'])}
    <text x="128" y="499" font-size="6.2" font-weight="bold" fill="{C['ink']}" text-anchor="middle">PAS–RBP Axis</text>
  </g>

  <!-- c2: Zero-Leakage chr20-22 Multi-Tier Validation -->
  <g id="n:c2_val" data-kind="node">
    <text x="233" y="414" font-size="6.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Zero-leakage chr20-22</text>
    <rect x="184" y="421" width="98" height="72" rx="2" fill="#FFFFFF" stroke="{C['slate_m']}" stroke-width="0.6"/>
    <!-- Axes + diagonal -->
    <line x1="194" y1="426" x2="194" y2="490" stroke="{C['ink']}" stroke-width="0.6"/>
    <line x1="194" y1="490" x2="274" y2="490" stroke="{C['ink']}" stroke-width="0.6"/>
    <line x1="194" y1="490" x2="268" y2="426" stroke="{C['slate_m']}" stroke-width="0.5" stroke-dasharray="2,1.5"/>
    {sc_svg}
    <text x="200" y="435" font-size="5.6" font-weight="bold" fill="{C['blue_d']}">Std-QC r=0.922</text>
    <text x="200" y="443" font-size="5.6" font-weight="bold" fill="{C['grn_d']}">2-PAS  r=0.941</text>
    <text x="233" y="502" font-size="5.8" fill="{C['muted']}" text-anchor="middle">Observed vs. Predicted PAU</text>
  </g>

  <!-- c3: Autoimmune Target -> Pathway -> RBP -> ASO Sankey Diagram -->
  <g id="n:c3_sankey" data-kind="node">
    <text x="398" y="414" font-size="6.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Autoimmune targets / ASO leads</text>
    {''.join(sankey_svg)}
  </g>
</svg>'''

    p = OUT_DIR / "immunoaso_regchat_fig1.svg"
    p.write_text(svg, encoding="utf-8")
    print(f"Wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    build_svg()
