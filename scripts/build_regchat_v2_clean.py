#!/usr/bin/env python3
"""
ImmunoASO 3-Tier (a / b / c) Architecture Figure — v2 Decluttered & Harmonized
==============================================================================
Refined using FigGenie-paper-diagram-skill print-physics & visual restraint rules:
  - Harmonized Nature 3-hue palette across a -> b -> c:
      1. Deep Steel Blue (#2B5B8C / #5E8BC0 / #DCE9F7)  — sequence, backbone, validation
      2. Sage Teal       (#1D7A6E / #4BA99B / #D3F0EB)  — 2'-MOE ASO, PAS-Trans, leads
      3. Muted Terracotta(#C85A3A / #E08B63 / #FBE6DC)  — pPAS, RBP, FiLM & scoring gates
  - Panel a: 3 equal-height aligned cards on soft #F8FAFC ground (Mechanism, ImmunoASODB, Inputs)
  - Panel b: Radically decluttered 2-zone horizontal pipeline with orthogonal routing buses
             (ZERO snaking wires, ZERO crossed diagonal arrows, aligned Step 1 & Step 2)
  - Panel c: 3 harmonized downstream panels (RBP Matrix+Graph, chr20-22 Scatter, Autoimmune Sankey)

100% Pure Mathematical Vector SVG (504 x 504 pt) -> FigGenie lint + embed_fonts + PDF + PPTX.
"""
from pathlib import Path
import math

OUT_DIR = Path(r"e:\Projects\04_项目管理\计算相关内容\immuno_apa_design\runs\v2_production\fig1_regchat_style")
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 504, 504  # Balanced square-ish double-column print size (7.0 x 7.0 in)
FONT = "'TeX Gyre Heros', 'Helvetica Neue', Helvetica, Arimo, Arial, sans-serif"

# Harmonized Nature 3-Hue + Neutral Slate Palette (strictly restrained!)
C = {
    "ink": "#1E293B",
    "muted": "#475569",
    "light_ink": "#64748B",
    "border": "#94A3B8",
    "dark_bd": "#475569",
    "tier_bg": "#F7F9FC",
    "card_bg": "#FFFFFF",
    "hdr_bg": "#475569",
    # Hue 1: Deep Steel Blue
    "b_d": "#2B5B8C", "b_m": "#5E8BC0", "b_l": "#D6E6F5", "b_p": "#EFF5FB",
    # Hue 2: Sage Teal / Emerald
    "t_d": "#1B7A6E", "t_m": "#4BA99B", "t_l": "#D1EFEA", "t_p": "#EEF9F7",
    # Hue 3: Muted Terracotta / Warm Amber
    "w_d": "#C25638", "w_m": "#E08764", "w_l": "#FBE3D8", "w_p": "#FDF4F0",
    # Neutral Slate
    "s_d": "#334155", "s_m": "#94A3B8", "s_l": "#E2E8F0", "s_p": "#F1F5F9",
}


def db_cylinder(cx, cy, rx, ry, h, fill, top_fill, stroke="#334155", label=""):
    x0, x1 = cx - rx, cx + rx
    y0, y1 = cy, cy + h
    out = [
        f'<path d="M {x0} {y0} L {x0} {y1} A {rx} {ry} 0 0 0 {x1} {y1} L {x1} {y0} Z" fill="{fill}" stroke="{stroke}" stroke-width="0.6"/>',
        f'<ellipse cx="{cx}" cy="{y0}" rx="{rx}" ry="{ry}" fill="{top_fill}" stroke="{stroke}" stroke-width="0.6"/>',
        f'<path d="M {x0} {y0+h*0.42:.1f} A {rx} {ry} 0 0 0 {x1} {y0+h*0.42:.1f}" fill="none" stroke="{stroke}" stroke-width="0.4" opacity="0.45"/>',
    ]
    if label:
        out.append(f'<text x="{cx}" y="{y1+ry+8.5:.1f}" font-size="6.0" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">{label}</text>')
    return "\n    ".join(out)


def matrix_grid(x, y, rows, cols, cw, ch, pal, seed=0, border="#475569"):
    out = [f'<rect x="{x}" y="{y}" width="{cols*cw:.1f}" height="{rows*ch:.1f}" fill="#FFFFFF" stroke="{border}" stroke-width="0.6"/>']
    for r in range(rows):
        for c in range(cols):
            col = pal[(r * 3 + c * 5 + seed) % len(pal)]
            out.append(
                f'<rect x="{x + c*cw + 0.35:.1f}" y="{y + r*ch + 0.35:.1f}" '
                f'width="{cw - 0.7:.1f}" height="{ch - 0.7:.1f}" fill="{col}" stroke="{border}" stroke-width="0.22"/>'
            )
    return "\n    ".join(out)


def neural_trap(x, y, w, h, n1=4, n2=3, n3=2, bg="#D6E6F5", node_fill="#5E8BC0", stroke="#2B5B8C"):
    out = [
        f'<polygon points="{x},{y} {x+w},{y+h*0.14:.1f} {x+w},{y+h*0.86:.1f} {x},{y+h}" fill="{bg}" stroke="{stroke}" stroke-width="0.55"/>'
    ]
    layers = [(x + 7, n1), (x + w * 0.5, n2), (x + w - 7, n3)]
    pts = [[(lx, y + h * (i + 1) / (cnt + 1)) for i in range(cnt)] for lx, cnt in layers]
    for l in range(len(pts) - 1):
        for x1, y1 in pts[l]:
            for x2, y2 in pts[l + 1]:
                out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="0.38" opacity="0.5"/>')
    for layer in pts:
        for lx, ly in layer:
            out.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="2.3" fill="{node_fill}" stroke="#FFFFFF" stroke-width="0.45"/>')
    return "\n    ".join(out)


def star_graph(cx, cy, r_out=18):
    cols = [C["b_m"], C["t_m"], C["w_m"], C["b_l"], C["t_l"], C["w_l"], C["b_m"], C["t_m"]]
    out = []
    for i, col in enumerate(cols):
        ang = 2 * math.pi * i / len(cols) - 0.35
        nx, ny = cx + r_out * math.cos(ang), cy + r_out * math.sin(ang)
        out.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{C["s_m"]}" stroke-width="0.6"/>')
        out.append(f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="2.8" fill="{col}" stroke="{C["s_d"]}" stroke-width="0.45"/>')
    out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.0" fill="{C["w_m"]}" stroke="{C["w_d"]}" stroke-width="0.6"/>')
    return "\n    ".join(out)


def sankey_ribbon(x0, y0a, y0b, x1, y1a, y1b, fill, op=0.38):
    xm = 0.5 * (x0 + x1)
    d = (
        f"M {x0:.1f} {y0a:.1f} C {xm:.1f} {y0a:.1f}, {xm:.1f} {y1a:.1f}, {x1:.1f} {y1a:.1f} "
        f"L {x1:.1f} {y1b:.1f} C {xm:.1f} {y1b:.1f}, {xm:.1f} {y0b:.1f}, {x0:.1f} {y0b:.1f} Z"
    )
    return f'<path d="{d}" fill="{fill}" opacity="{op}"/>'


def down_arrow_block(cx, y0, length=13, sw=7.0, hw=14.0, hl=5.5, fill="#475569"):
    y1, y2 = y0 + length - hl, y0 + length
    pts = f"{cx-sw/2},{y0} {cx+sw/2},{y0} {cx+sw/2},{y1} {cx+hw/2},{y1} {cx},{y2} {cx-hw/2},{y1} {cx-sw/2},{y1}"
    return f'<polygon points="{pts}" fill="{fill}"/>'


def build_svg():
    pal_blue = ["#FFFFFF", C["b_p"], C["b_l"], C["b_m"], C["b_d"]]
    pal_warm = ["#FFFFFF", C["w_p"], C["w_l"], C["w_m"], C["b_l"]]
    pal_teal = ["#FFFFFF", C["t_p"], C["t_l"], C["t_m"], C["t_d"]]
    pal_gray = ["#FFFFFF", "#F1F5F9", "#CBD5E1", "#94A3B8", "#475569"]

    # Zero-leakage chr20-22 scatter points (y = 472..408, x = 196..268)
    pts = [
        (0.08, 0.06, C["b_m"]), (0.15, 0.17, C["b_m"]), (0.22, 0.20, C["b_m"]), (0.30, 0.32, C["b_m"]),
        (0.38, 0.36, C["b_m"]), (0.46, 0.48, C["b_m"]), (0.54, 0.51, C["b_m"]), (0.62, 0.64, C["b_m"]),
        (0.70, 0.68, C["b_m"]), (0.78, 0.80, C["b_m"]), (0.86, 0.84, C["b_m"]), (0.93, 0.92, C["b_m"]),
        (0.12, 0.11, C["t_m"]), (0.25, 0.27, C["t_m"]), (0.42, 0.44, C["t_m"]), (0.58, 0.60, C["t_m"]),
        (0.74, 0.76, C["t_m"]), (0.89, 0.90, C["t_m"]), (0.19, 0.16, C["w_m"]), (0.49, 0.46, C["w_m"]),
        (0.66, 0.69, C["w_m"]), (0.82, 0.79, C["w_m"]),
    ]
    sc_svg = "".join(
        f'<circle cx="{196 + x*68:.1f}" cy="{474 - y*60:.1f}" r="2.0" fill="{col}" opacity="0.88"/>'
        for x, y, col in pts
    )

    # Harmonized 4-Column Autoimmune Sankey (326, 372, 418, 464)
    sankey = [
        sankey_ribbon(331, 408, 420, 372, 408, 420, C["b_m"], 0.40),
        sankey_ribbon(331, 422, 434, 372, 414, 426, C["b_m"], 0.32),
        sankey_ribbon(331, 436, 448, 372, 430, 444, C["t_m"], 0.40),
        sankey_ribbon(331, 450, 462, 372, 448, 462, C["t_m"], 0.34),
        sankey_ribbon(331, 464, 476, 372, 466, 478, C["w_m"], 0.40),

        sankey_ribbon(377, 408, 424, 418, 408, 424, C["b_m"], 0.36),
        sankey_ribbon(377, 430, 444, 418, 430, 444, C["t_m"], 0.36),
        sankey_ribbon(377, 448, 462, 418, 446, 460, C["t_m"], 0.36),
        sankey_ribbon(377, 466, 478, 418, 462, 476, C["w_m"], 0.36),

        sankey_ribbon(423, 408, 428, 464, 412, 434, C["t_m"], 0.38),
        sankey_ribbon(423, 430, 452, 464, 434, 456, C["t_m"], 0.34),
        sankey_ribbon(423, 454, 476, 464, 456, 476, C["b_m"], 0.34),

        # Column 1 bars (Target)
        f'<rect x="326" y="408" width="5" height="12" rx="1" fill="{C["b_d"]}"/>',
        f'<rect x="326" y="422" width="5" height="12" rx="1" fill="{C["b_m"]}"/>',
        f'<rect x="326" y="436" width="5" height="12" rx="1" fill="{C["t_d"]}"/>',
        f'<rect x="326" y="450" width="5" height="12" rx="1" fill="{C["t_m"]}"/>',
        f'<rect x="326" y="464" width="5" height="12" rx="1" fill="{C["w_d"]}"/>',
        # Column 2 bars (Axis)
        f'<rect x="372" y="408" width="5" height="18" rx="1" fill="{C["b_m"]}"/>',
        f'<rect x="372" y="430" width="5" height="14" rx="1" fill="{C["t_d"]}"/>',
        f'<rect x="372" y="448" width="5" height="14" rx="1" fill="{C["t_m"]}"/>',
        f'<rect x="372" y="466" width="5" height="12" rx="1" fill="{C["w_m"]}"/>',
        # Column 3 bars (RBP)
        f'<rect x="418" y="408" width="5" height="20" rx="1" fill="{C["w_d"]}"/>',
        f'<rect x="418" y="430" width="5" height="20" rx="1" fill="{C["b_m"]}"/>',
        f'<rect x="418" y="452" width="5" height="24" rx="1" fill="{C["t_d"]}"/>',
        # Column 4 bars (ASO)
        f'<rect x="464" y="412" width="5" height="36" rx="1" fill="{C["t_d"]}"/>',
        f'<rect x="464" y="452" width="5" height="24" rx="1" fill="{C["b_d"]}"/>',

        # Labels
        f'<text x="323" y="416" font-size="6.0" fill="{C["ink"]}" text-anchor="end">IFNAR1/2</text>',
        f'<text x="323" y="430" font-size="6.0" fill="{C["ink"]}" text-anchor="end">STAT1</text>',
        f'<text x="323" y="444" font-size="6.0" fill="{C["ink"]}" text-anchor="end">CD40</text>',
        f'<text x="323" y="458" font-size="6.0" fill="{C["ink"]}" text-anchor="end">IKZF1</text>',
        f'<text x="323" y="472" font-size="6.0" fill="{C["ink"]}" text-anchor="end">TRAF6</text>',

        f'<text x="374.5" y="419" font-size="5.6" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">IFN</text>',
        f'<text x="374.5" y="439" font-size="5.6" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">B-cell</text>',
        f'<text x="374.5" y="457" font-size="5.6" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">T-cell</text>',
        f'<text x="374.5" y="474" font-size="5.6" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">NF-κB</text>',

        f'<text x="420.5" y="420" font-size="5.6" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">CSTF2</text>',
        f'<text x="420.5" y="442" font-size="5.6" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">PABPC4</text>',
        f'<text x="420.5" y="466" font-size="5.6" font-weight="bold" fill="{C["ink"]}" text-anchor="middle">PUM2</text>',

        f'<text x="472" y="432" font-size="5.8" font-weight="bold" fill="{C["t_d"]}">MOE</text>',
        f'<text x="472" y="466" font-size="5.8" font-weight="bold" fill="{C["b_d"]}">5mC</text>',

        f'<text x="328.5" y="489" font-size="6.2" font-weight="bold" fill="{C["muted"]}" text-anchor="middle">Target</text>',
        f'<text x="374.5" y="489" font-size="6.2" font-weight="bold" fill="{C["muted"]}" text-anchor="middle">Axis</text>',
        f'<text x="420.5" y="489" font-size="6.2" font-weight="bold" fill="{C["muted"]}" text-anchor="middle">RBP</text>',
        f'<text x="466.5" y="489" font-size="6.2" font-weight="bold" fill="{C["muted"]}" text-anchor="middle">ASO</text>',
    ]

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}pt" height="{H}pt" font-family="{FONT}">
  <defs>
    <marker id="arr" viewBox="0 0 8 8" refX="6.6" refY="4" markerWidth="4.4" markerHeight="4.4" orient="auto-start-reverse">
      <path d="M 0.5 1.2 L 7 4 L 0.5 6.8 z" fill="{C['dark_bd']}"/>
    </marker>
    <marker id="arr-b" viewBox="0 0 8 8" refX="6.6" refY="4" markerWidth="4.4" markerHeight="4.4" orient="auto-start-reverse">
      <path d="M 0.5 1.2 L 7 4 L 0.5 6.8 z" fill="{C['b_d']}"/>
    </marker>
    <marker id="arr-t" viewBox="0 0 8 8" refX="6.6" refY="4" markerWidth="4.4" markerHeight="4.4" orient="auto-start-reverse">
      <path d="M 0.5 1.2 L 7 4 L 0.5 6.8 z" fill="{C['t_d']}"/>
    </marker>
    <marker id="arr-w" viewBox="0 0 8 8" refX="6.6" refY="4" markerWidth="4.4" markerHeight="4.4" orient="auto-start-reverse">
      <path d="M 0.5 1.2 L 7 4 L 0.5 6.8 z" fill="{C['w_d']}"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ======================================================================= -->
  <!-- PANEL a: Harmonized Top Tier (3 equal-height crisp cards on #F7F9FC)    -->
  <!-- ======================================================================= -->
  <rect x="6" y="4" width="492" height="114" rx="10" fill="{C['tier_bg']}"/>
  <text x="5" y="13.5" font-size="10.0" font-weight="bold" fill="{C['ink']}">a</text>

  <!-- a1: Biological Mechanism -->
  <g id="c:a1_bio" data-kind="container">
    <rect x="14" y="10" width="144" height="102" rx="8" fill="#FFFFFF" stroke="{C['border']}" stroke-width="0.7"/>
    <rect x="24" y="13" width="124" height="14" rx="3" fill="{C['b_p']}"/>
    <text x="86" y="22.3" font-size="6.8" font-weight="bold" fill="{C['b_d']}" text-anchor="middle">3'UTR APA Steric Blocking</text>

    <!-- Displaced RBP + T-bar -->
    <ellipse cx="64" cy="40" rx="22" ry="7.2" fill="{C['w_l']}" stroke="{C['w_d']}" stroke-width="0.65" stroke-dasharray="2.2,1.4"/>
    <text x="64" y="42.1" font-size="5.8" font-weight="bold" fill="{C['w_d']}" text-anchor="middle">CSTF2/PUM2</text>
    <line x1="64" y1="47.5" x2="64" y2="55.5" stroke="{C['w_d']}" stroke-width="1.0"/>
    <line x1="59" y1="55.5" x2="69" y2="55.5" stroke="{C['w_d']}" stroke-width="1.3"/>

    <!-- Seamless CDS + 3'UTR mRNA track -->
    <line x1="22" y1="68" x2="149" y2="68" stroke="{C['ink']}" stroke-width="1.15"/>
    <rect x="24" y="64" width="20" height="8" rx="1" fill="{C['b_m']}"/>
    <rect x="44" y="65.8" width="99" height="4.4" rx="0.8" fill="{C['b_l']}"/>
    <!-- 2'-MOE ASO duplex -->
    <line x1="48" y1="61" x2="80" y2="61" stroke="{C['t_d']}" stroke-width="1.4"/>
    <line x1="52" y1="61" x2="52" y2="66" stroke="{C['t_d']}" stroke-width="0.7"/>
    <line x1="58" y1="61" x2="58" y2="66" stroke="{C['t_d']}" stroke-width="0.7"/>
    <line x1="64" y1="61" x2="64" y2="66" stroke="{C['t_d']}" stroke-width="0.7"/>
    <line x1="70" y1="61" x2="70" y2="66" stroke="{C['t_d']}" stroke-width="0.7"/>
    <line x1="76" y1="61" x2="76" y2="66" stroke="{C['t_d']}" stroke-width="0.7"/>
    <text x="116" y="59.5" font-size="6.0" font-weight="bold" fill="{C['t_d']}" text-anchor="middle">2'-MOE ASO</text>

    <circle cx="64" cy="68" r="2.5" fill="{C['w_d']}"/>
    <text x="64" y="79.5" font-size="6.0" font-weight="bold" fill="{C['w_d']}" text-anchor="middle">pPAS</text>
    <circle cx="122" cy="68" r="2.5" fill="{C['t_d']}"/>
    <text x="122" y="79.5" font-size="6.0" font-weight="bold" fill="{C['t_d']}" text-anchor="middle">dPAS</text>

    <rect x="26" y="87" width="120" height="17" rx="8.5" fill="{C['t_p']}" stroke="{C['t_m']}" stroke-width="0.6"/>
    <text x="86" y="97.5" font-size="6.2" font-weight="bold" fill="{C['t_d']}" text-anchor="middle">pPAS Block → dPAS Rescue</text>
  </g>

  <!-- a2: ImmunoASODB (Harmonized slate/blue/teal cylinders + orthogonal bus!) -->
  <g id="c:a2_db" data-kind="container">
    <rect x="164" y="10" width="154" height="102" rx="8" fill="#FFFFFF" stroke="{C['border']}" stroke-width="0.7"/>
    <rect x="174" y="13" width="134" height="14" rx="3" fill="{C['hdr_bg']}"/>
    <text x="241" y="22.3" font-size="6.8" font-weight="bold" fill="#FFFFFF" text-anchor="middle">ImmunoASODB</text>

    {db_cylinder(192, 34, 13, 3.6, 16, C['b_l'], C['b_p'], C['b_d'], "PolyASite")}
    {db_cylinder(241, 34, 13, 3.6, 16, C['t_l'], C['t_p'], C['t_d'], "eCLIP 126")}
    {db_cylinder(290, 34, 13, 3.6, 16, C['w_l'], C['w_p'], C['w_d'], "GTEx / Atlas")}

    <!-- Clean orthogonal collector bus -> unified DB -->
    <line x1="192" y1="65" x2="192" y2="71" stroke="{C['dark_bd']}" stroke-width="0.75"/>
    <line x1="290" y1="65" x2="290" y2="71" stroke="{C['dark_bd']}" stroke-width="0.75"/>
    <line x1="192" y1="71" x2="290" y2="71" stroke="{C['dark_bd']}" stroke-width="0.75"/>
    <line x1="241" y1="65" x2="241" y2="77.5" stroke="{C['dark_bd']}" stroke-width="0.8" marker-end="url(#arr)"/>

    {db_cylinder(241, 82, 15, 3.8, 18, C['s_d'], C['dark_bd'], C['ink'])}
    <text x="195" y="94" font-size="6.0" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Multi-Omics</text>
    <text x="195" y="102" font-size="5.8" fill="{C['muted']}" text-anchor="middle">&amp; HELM DB</text>
  </g>

  <!-- a3: Input Data Matrices (Clean aligned columns, zero rotated-text crowding) -->
  <g id="c:a3_inputs" data-kind="container">
    <rect x="324" y="10" width="168" height="102" rx="8" fill="#FFFFFF" stroke="{C['border']}" stroke-width="0.7"/>
    <rect x="334" y="13" width="148" height="14" rx="3" fill="{C['hdr_bg']}"/>
    <text x="408" y="22.3" font-size="6.8" font-weight="bold" fill="#FFFFFF" text-anchor="middle">Multi-Modal Inputs</text>

    <text x="357" y="38" font-size="6.2" font-weight="bold" fill="{C['b_d']}" text-anchor="middle">16-kb (10-ch)</text>
    {matrix_grid(333, 42, 6, 6, 8.0, 8.2, pal_blue, 1, C['b_d'])}

    <text x="415" y="38" font-size="6.2" font-weight="bold" fill="{C['w_d']}" text-anchor="middle">GTEx (68t)</text>
    {matrix_grid(391, 42, 6, 6, 8.0, 8.2, pal_warm, 2, C['w_d'])}

    <text x="466" y="38" font-size="6.2" font-weight="bold" fill="{C['t_d']}" text-anchor="middle">PAS Omics</text>
    {matrix_grid(452, 42, 6, 3, 9.2, 8.2, pal_teal, 3, C['t_d'])}

    <text x="408" y="104" font-size="5.8" fill="{C['muted']}" text-anchor="middle">DNA · PhastCons · RNA Struct · GENCODE · Tissues</text>
  </g>

  <!-- Clean Down Block Arrow a -> b -->
  {down_arrow_block(252, 120, length=14, sw=7, hw=14, hl=5.5, fill=C['dark_bd'])}

  <!-- ======================================================================= -->
  <!-- PANEL b: DECLUTTERED 2-ZONE MODULAR ENGINE (Strict Orthogonal Grid!)    -->
  <!-- ======================================================================= -->
  <text x="5" y="144" font-size="10.0" font-weight="bold" fill="{C['ink']}">b</text>
  <rect x="14" y="136" width="478" height="218" rx="12" fill="#FFFFFF" stroke="{C['dark_bd']}" stroke-width="0.8" stroke-dasharray="4,2.5"/>

  <!-- Subtle vertical divider separating Step 1 (Left) & Step 2 (Right) -->
  <line x1="208" y1="146" x2="208" y2="344" stroke="{C['s_l']}" stroke-width="1.0" stroke-dasharray="3,2.5"/>

  <!-- ==================== STEP 1 (Left Zone: x=22..200) ==================== -->
  <rect x="28" y="144" width="166" height="15" rx="3" fill="{C['b_p']}" stroke="{C['b_m']}" stroke-width="0.65"/>
  <text x="111" y="153.8" font-size="6.8" font-weight="bold" fill="{C['b_d']}" text-anchor="middle">Step 1: Dual-Resolution Encoding</text>

  <!-- Row 1: Global 16-kb Backbone -->
  <g id="n:s1_global" data-kind="node">
    <rect x="26" y="170" width="170" height="70" rx="5" fill="{C['tier_bg']}" stroke="{C['b_l']}" stroke-width="0.65"/>
    <text x="33" y="181" font-size="6.4" font-weight="bold" fill="{C['b_d']}">Global 16-kb Context (8-bp)</text>

    {matrix_grid(33, 189, 4, 4, 7.2, 7.2, pal_blue, 0, C['b_d'])}
    <text x="47.4" y="229" font-size="5.8" fill="{C['muted']}" text-anchor="middle">10-ch Seq</text>

    <line x1="63" y1="203.5" x2="77" y2="203.5" stroke="{C['b_d']}" stroke-width="0.85" marker-end="url(#arr-b)"/>

    {neural_trap(80, 185, 44, 37, 4, 3, 2, C['b_l'], C['b_m'], C['b_d'])}
    <text x="102" y="232" font-size="6.0" font-weight="bold" fill="{C['b_d']}" text-anchor="middle">U-Net + Trans 8×</text>

    <line x1="125" y1="203.5" x2="140" y2="203.5" stroke="{C['b_d']}" stroke-width="0.85" marker-end="url(#arr-b)"/>

    {matrix_grid(143, 186, 5, 2, 7.5, 6.8, pal_teal, 1, C['t_d'])}
    <text x="150.5" y="231" font-size="5.8" font-weight="bold" fill="{C['t_d']}" text-anchor="middle">APA · RBP</text>
  </g>

  <!-- Row 2: Local 1-bp Cis + GTEx v10 FiLM -->
  <g id="n:s1_local" data-kind="node">
    <rect x="26" y="256" width="170" height="82" rx="5" fill="{C['w_p']}" stroke="{C['w_l']}" stroke-width="0.65"/>
    <text x="33" y="267" font-size="6.4" font-weight="bold" fill="{C['w_d']}">Local 1-bp Cis + GTEx FiLM</text>

    {matrix_grid(33, 275, 2, 4, 7.2, 7.0, pal_blue, 2, C['b_d'])}
    <text x="47.4" y="297" font-size="5.6" fill="{C['muted']}" text-anchor="middle">256-bp</text>
    {matrix_grid(33, 303, 2, 4, 7.2, 7.0, pal_warm, 1, C['w_d'])}
    <text x="47.4" y="325" font-size="5.6" fill="{C['muted']}" text-anchor="middle">GTEx 68t</text>

    <line x1="63" y1="282" x2="77" y2="288" stroke="{C['b_d']}" stroke-width="0.8" marker-end="url(#arr-b)"/>
    <line x1="63" y1="310" x2="77" y2="304" stroke="{C['w_d']}" stroke-width="0.8" marker-end="url(#arr-w)"/>

    {neural_trap(80, 277, 44, 37, 4, 3, 2, C['w_l'], C['w_m'], C['w_d'])}
    <text x="102" y="324" font-size="6.0" font-weight="bold" fill="{C['w_d']}" text-anchor="middle">Cis + FiLM (γ,β)</text>

    <line x1="125" y1="295.5" x2="140" y2="295.5" stroke="{C['w_d']}" stroke-width="0.85" marker-end="url(#arr-w)"/>

    {matrix_grid(143, 278, 5, 2, 7.5, 6.8, pal_warm, 2, C['w_d'])}
    <text x="150.5" y="323" font-size="5.8" font-weight="bold" fill="{C['w_d']}" text-anchor="middle">Tokens h'</text>
  </g>

  <!-- Clean Orthogonal Collector Bus: Step 1 -> Step 2 (centered cleanly into PAS Transformer 3x at y=214) -->
  <path d="M 196 205 L 216 205 L 216 214 L 224 214" fill="none" stroke="{C['dark_bd']}" stroke-width="0.95" marker-end="url(#arr)"/>
  <path d="M 196 296 L 216 296 L 216 214" fill="none" stroke="{C['dark_bd']}" stroke-width="0.95"/>

  <!-- ==================== STEP 2 (Right Zone: x=224..484) ================== -->
  <rect x="226" y="144" width="252" height="15" rx="3" fill="{C['t_p']}" stroke="{C['t_m']}" stroke-width="0.65"/>
  <text x="352" y="153.8" font-size="6.8" font-weight="bold" fill="{C['t_d']}" text-anchor="middle">Step 2: Competitive PAS &amp; In Silico ASO Screening</text>

  <!-- Col 1: PAS Transformer 3x + Predicted PAU + Bidirectional In Silico Tiling Loop -->
  <g id="n:s2_pas" data-kind="node">
    <rect x="226" y="170" width="98" height="86" rx="5" fill="{C['t_p']}" stroke="{C['t_d']}" stroke-width="0.75"/>
    <text x="275" y="181.5" font-size="6.6" font-weight="bold" fill="{C['t_d']}" text-anchor="middle">PAS Transformer (3×)</text>

    <!-- Symmetric elliptical competition arcs -->
    <path d="M 248 208 A 13.5 10 0 0 1 275 208" fill="none" stroke="{C['t_d']}" stroke-width="0.85"/>
    <path d="M 275 208 A 13.5 10 0 0 1 302 208" fill="none" stroke="{C['t_d']}" stroke-width="0.85"/>
    <path d="M 248 208 A 27 17 0 0 1 302 208" fill="none" stroke="{C['t_d']}" stroke-width="0.85"/>
    <circle cx="248" cy="215" r="8.0" fill="{C['w_m']}"/>
    <text x="248" y="217.3" font-size="6.4" font-weight="bold" fill="#FFFFFF" text-anchor="middle">P1</text>
    <circle cx="275" cy="215" r="8.0" fill="{C['b_m']}"/>
    <text x="275" y="217.3" font-size="6.4" font-weight="bold" fill="#FFFFFF" text-anchor="middle">P2</text>
    <circle cx="302" cy="215" r="8.0" fill="{C['t_d']}"/>
    <text x="302" y="217.3" font-size="6.4" font-weight="bold" fill="#FFFFFF" text-anchor="middle">PK</text>

    <rect x="236" y="232" width="78" height="16" rx="3" fill="#FFFFFF" stroke="{C['t_m']}" stroke-width="0.55"/>
    <text x="275" y="242.2" font-size="6.0" font-weight="bold" fill="{C['ink']}" text-anchor="middle">s_k + α·log P_global</text>
  </g>

  <!-- Vertical arrow -> Predicted PAU Rescue Box (WT vs +ASO) -->
  <line x1="275" y1="256" x2="275" y2="270" stroke="{C['t_d']}" stroke-width="0.9" marker-end="url(#arr-t)"/>

  <g id="n:s2_pau" data-kind="node">
    <rect x="226" y="272" width="98" height="66" rx="5" fill="#FFFFFF" stroke="{C['b_m']}" stroke-width="0.7"/>
    <text x="275" y="283.5" font-size="6.5" font-weight="bold" fill="{C['b_d']}" text-anchor="middle">In Silico ASO Tiling</text>
    <!-- Clean WT vs +ASO rescue bars -->
    <text x="246" y="299" font-size="6.0" font-weight="bold" fill="{C['muted']}" text-anchor="end">WT</text>
    <rect x="250" y="292.5" width="46" height="8" rx="1" fill="{C['w_m']}"/>
    <rect x="297" y="292.5" width="14" height="8" rx="1" fill="{C['t_m']}"/>

    <text x="246" y="313.5" font-size="6.0" font-weight="bold" fill="{C['t_d']}" text-anchor="end">+ASO</text>
    <rect x="250" y="307" width="13" height="8" rx="1" fill="{C['w_l']}"/>
    <rect x="264" y="307" width="47" height="8" rx="1" fill="{C['t_d']}"/>

    <text x="275" y="329" font-size="5.8" font-weight="bold" fill="{C['b_d']}" text-anchor="middle">Native &amp; Immune FiLM ΔPAU</text>
  </g>

  <!-- Col 2: Clean Orthogonal Vertical Bus -> 3 Aligned Lead-Scoring Gates (G1, G2, G3) -->
  <path d="M 324 305 L 335 305 L 335 196 L 344 196" fill="none" stroke="{C['dark_bd']}" stroke-width="0.85" marker-end="url(#arr)"/>
  <line x1="335" y1="254" x2="344" y2="254" stroke="{C['dark_bd']}" stroke-width="0.85" marker-end="url(#arr)"/>
  <line x1="335" y1="312" x2="344" y2="312" stroke="{C['dark_bd']}" stroke-width="0.85" marker-end="url(#arr)"/>
  <line x1="335" y1="305" x2="335" y2="312" stroke="{C['dark_bd']}" stroke-width="0.85"/>

  <g id="n:g1_dpau" data-kind="node">
    <rect x="346" y="176" width="70" height="40" rx="5" fill="{C['b_p']}" stroke="{C['b_d']}" stroke-width="0.7"/>
    <text x="381" y="191.5" font-size="6.6" font-weight="bold" fill="{C['b_d']}" text-anchor="middle">G1 · ΔPAU</text>
    <text x="381" y="203.5" font-size="5.8" fill="{C['muted']}" text-anchor="middle">pPAS → dPAS</text>
  </g>
  <g id="n:g2_chemgt" data-kind="node">
    <rect x="346" y="234" width="70" height="40" rx="5" fill="{C['w_p']}" stroke="{C['w_d']}" stroke-width="0.7"/>
    <text x="381" y="249.5" font-size="6.6" font-weight="bold" fill="{C['w_d']}" text-anchor="middle">G2 · ChemGT</text>
    <text x="381" y="261.5" font-size="5.8" fill="{C['muted']}" text-anchor="middle">97k ASO Atlas</text>
  </g>
  <g id="n:g3_stealth" data-kind="node">
    <rect x="346" y="292" width="70" height="40" rx="5" fill="{C['t_p']}" stroke="{C['t_d']}" stroke-width="0.7"/>
    <text x="381" y="307.5" font-size="6.6" font-weight="bold" fill="{C['t_d']}" text-anchor="middle">G3 · Stealth</text>
    <text x="381" y="319.5" font-size="5.8" fill="{C['muted']}" text-anchor="middle">TLR7/8/9 · CpG</text>
  </g>

  <!-- Col 3: Clean Orthogonal Merge -> Pareto Lead Selection Curve -->
  <line x1="416" y1="196" x2="426" y2="196" stroke="{C['dark_bd']}" stroke-width="0.85"/>
  <line x1="416" y1="254" x2="434" y2="254" stroke="{C['dark_bd']}" stroke-width="0.85" marker-end="url(#arr)"/>
  <line x1="416" y1="312" x2="426" y2="312" stroke="{C['dark_bd']}" stroke-width="0.85"/>
  <line x1="426" y1="196" x2="426" y2="312" stroke="{C['dark_bd']}" stroke-width="0.85"/>

  <g id="n:s2_pareto" data-kind="node">
    <rect x="436" y="176" width="44" height="156" rx="5" fill="{C['tier_bg']}" stroke="{C['border']}" stroke-width="0.65"/>
    <text x="458" y="189" font-size="6.2" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Pareto</text>
    <!-- Clean bell/score curve with top-lead threshold -->
    <line x1="444" y1="202" x2="444" y2="310" stroke="{C['s_m']}" stroke-width="0.65" stroke-dasharray="2,1.5"/>
    <path d="M 444 205 C 446 228, 474 242, 474 256 C 474 270, 446 284, 444 308" fill="{C['t_l']}" stroke="{C['t_d']}" stroke-width="1.0" fill-opacity="0.55"/>
    <rect x="444" y="205" width="16" height="24" fill="none" stroke="{C['w_d']}" stroke-width="0.75"/>
    <text x="458" y="323" font-size="5.8" font-weight="bold" fill="{C['t_d']}" text-anchor="middle">90 Leads</text>
  </g>

  <!-- Clean Down Block Arrow b -> c -->
  {down_arrow_block(252, 356, length=14, sw=7, hw=14, hl=5.5, fill=C['dark_bd'])}

  <!-- ======================================================================= -->
  <!-- PANEL c: Harmonized Bottom Tier (3 Downstream Analysis Panels)          -->
  <!-- ======================================================================= -->
  <text x="5" y="380" font-size="10.0" font-weight="bold" fill="{C['ink']}">c</text>
  <rect x="14" y="372" width="478" height="126" rx="10" fill="{C['tier_bg']}" stroke="{C['border']}" stroke-width="0.7"/>

  <!-- c1: RBP Displacement & Network -->
  <g id="n:c1_rbp" data-kind="node">
    <rect x="20" y="378" width="148" height="114" rx="6" fill="#FFFFFF" stroke="{C['s_l']}" stroke-width="0.65"/>
    <text x="94" y="391" font-size="6.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">RBP Displacement / ΔPAU</text>
    {matrix_grid(32, 402, 6, 5, 11.2, 11.2, pal_gray, 1, C['s_d'])}
    <text x="26" y="436" font-size="6.0" fill="{C['muted']}" text-anchor="middle" transform="rotate(-90 26 436)">Loci</text>
    <text x="60" y="482" font-size="6.0" fill="{C['muted']}" text-anchor="middle">126 RBPs</text>

    {star_graph(130, 436, 21)}
    <text x="130" y="482" font-size="6.0" font-weight="bold" fill="{C['ink']}" text-anchor="middle">PAS–RBP Axis</text>
  </g>

  <!-- c2: Zero-Leakage chr20-22 Validation -->
  <g id="n:c2_val" data-kind="node">
    <rect x="174" y="378" width="112" height="114" rx="6" fill="#FFFFFF" stroke="{C['s_l']}" stroke-width="0.65"/>
    <text x="230" y="391" font-size="6.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Zero-Leakage chr20-22</text>
    <line x1="192" y1="406" x2="192" y2="476" stroke="{C['ink']}" stroke-width="0.7"/>
    <line x1="192" y1="476" x2="270" y2="476" stroke="{C['ink']}" stroke-width="0.7"/>
    <line x1="192" y1="476" x2="266" y2="408" stroke="{C['s_m']}" stroke-width="0.55" stroke-dasharray="2,1.5"/>
    {sc_svg}
    <text x="197" y="416" font-size="5.8" font-weight="bold" fill="{C['b_d']}">Std-QC r=0.922</text>
    <text x="197" y="425" font-size="5.8" font-weight="bold" fill="{C['t_d']}">2-PAS  r=0.941</text>
    <text x="231" y="487" font-size="5.8" fill="{C['muted']}" text-anchor="middle">Observed vs. Predicted PAU</text>
  </g>

  <!-- c3: Autoimmune Target -> Pathway -> RBP -> ASO Sankey -->
  <g id="n:c3_sankey" data-kind="node">
    <rect x="292" y="378" width="194" height="114" rx="6" fill="#FFFFFF" stroke="{C['s_l']}" stroke-width="0.65"/>
    <text x="389" y="391" font-size="6.8" font-weight="bold" fill="{C['ink']}" text-anchor="middle">Autoimmune Targets &amp; ASO Leads</text>
    {''.join(sankey)}
  </g>
</svg>'''

    p = OUT_DIR / "immunoaso_regchat_v2_clean.svg"
    p.write_text(svg, encoding="utf-8")
    print(f"Wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    build_svg()
