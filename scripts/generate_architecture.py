"""
DMG-3D Advanced System Architecture & Execution Flowchart Generator (Stdlib Only).

Generates:
- assets/readme/architecture/dmg3d-architecture-{dark,light}.svg (1200x680)
- assets/readme/architecture/dmg3d-flowchart-{dark,light}.svg (900x560)
"""

from __future__ import annotations

from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "readme" / "architecture"

THEMES = {
    "dark": {
        "bg": "#0B1120",
        "surface": "#111827",
        "panel": "#1E293B",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "cyan": "#06B6D4",
        "emerald": "#10B981",
        "violet": "#8B5CF6",
        "amber": "#F59E0B",
        "border": "rgba(248,250,252,0.14)",
    },
    "light": {
        "bg": "#FFFFFF",
        "surface": "#F8FAFC",
        "panel": "#F1F5F9",
        "text": "#0F172A",
        "muted": "#475569",
        "cyan": "#0284C7",
        "emerald": "#059669",
        "violet": "#7C3AED",
        "amber": "#D97706",
        "border": "rgba(15,23,42,0.14)",
    },
}


def render_architecture(t: dict[str, str]) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 680" width="1200" height="680" role="img" aria-labelledby="ar-t ar-d">
  <title id="ar-t">Extended Differential Motion-Gated 3D-CNN (DMG-3D) System Architecture</title>
  <desc id="ar-d">End-to-end DMG-3D architecture with Input Clip, Motion Gating Front End, 3D-CNN Backbone, Classification Head, and 4 detailed sub-modules (A-D).</desc>
  <defs>
    <marker id="arr-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{t['cyan']}" />
    </marker>
    <marker id="arr-e" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{t['emerald']}" />
    </marker>
    <marker id="arr-v" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{t['violet']}" />
    </marker>
    <style>
      .ah {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 13.5px; font-weight: 700; }}
      .at {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 0.9px; }}
      .as {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 11.5px; }}
      .flow {{ stroke-dasharray: 6 6; animation: fDash 3.5s linear infinite; }}
      @keyframes fDash {{ from {{ stroke-dashoffset: 48; }} to {{ stroke-dashoffset: 0; }} }}
      @media (prefers-reduced-motion: reduce) {{ .flow {{ animation: none; }} }}
    </style>
  </defs>

  <rect width="1200" height="680" rx="12" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="1199" height="679" rx="11.5" fill="none" stroke="{t['border']}" />

  <!-- Top End-to-End Pipeline -->
  <!-- Stage 1: Input Video Clip -->
  <g transform="translate(24, 24)">
    <rect width="146" height="148" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="14" y="24" class="at" fill="{t['cyan']}">INPUT CLIP</text>
    <rect x="22" y="42" width="54" height="38" rx="4" fill="{t['panel']}" stroke="{t['muted']}" stroke-opacity="0.5" />
    <rect x="32" y="36" width="54" height="38" rx="4" fill="{t['panel']}" stroke="{t['cyan']}" stroke-opacity="0.7" />
    <rect x="42" y="30" width="54" height="38" rx="4" fill="{t['panel']}" stroke="{t['emerald']}" />
    <text x="14" y="106" class="as" fill="{t['text']}">(B, 3, 16, 112, 112)</text>
    <text x="14" y="126" class="as" fill="{t['muted']}">SA-FARI RGB Frames</text>
  </g>
  <line x1="170" y1="98" x2="202" y2="98" stroke="{t['cyan']}" stroke-width="2" marker-end="url(#arr-c)" />

  <!-- Stage 2: Motion Gating Front End -->
  <g transform="translate(204, 24)">
    <rect width="346" height="148" rx="8" fill="{t['surface']}" stroke="{t['cyan']}" stroke-opacity="0.55" />
    <text x="14" y="24" class="at" fill="{t['cyan']}">MOTION GATING FRONT END</text>
    <rect x="14" y="36" width="148" height="58" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="24" y="56" class="ah" fill="{t['text']}">Motion Engine</text>
    <text x="24" y="76" class="as" fill="{t['muted']}">Diff + EMA → H_t</text>
    <rect x="184" y="36" width="148" height="58" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="194" y="56" class="ah" fill="{t['text']}">Adaptive Gate</text>
    <text x="194" y="76" class="as" fill="{t['muted']}">STE Binary Mask M</text>
    <line x1="162" y1="65" x2="182" y2="65" stroke="{t['cyan']}" stroke-width="1.6" marker-end="url(#arr-c)" />
    <rect x="14" y="104" width="318" height="32" rx="5" fill="{t['panel']}" stroke="{t['amber']}" stroke-opacity="0.7" />
    <text x="173" y="124" text-anchor="middle" class="as" fill="{t['amber']}">Idle Bypass: S_t &lt; ε_idle → 0-FLOP Exit</text>
  </g>
  <line x1="550" y1="98" x2="582" y2="98" stroke="{t['emerald']}" stroke-width="2" class="flow" marker-end="url(#arr-e)" />

  <!-- Stage 3: 3D-CNN Backbone -->
  <g transform="translate(584, 24)">
    <rect width="360" height="148" rx="8" fill="{t['surface']}" stroke="{t['emerald']}" stroke-opacity="0.55" />
    <text x="14" y="24" class="at" fill="{t['emerald']}">3D-CNN BACKBONE (TILED SPARSE)</text>
    <rect x="14" y="38" width="74" height="62" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="51" y="64" text-anchor="middle" class="ah" fill="{t['text']}">Stem</text>
    <text x="51" y="84" text-anchor="middle" class="as" fill="{t['muted']}">C=64</text>
    <rect x="98" y="38" width="74" height="62" rx="6" fill="{t['panel']}" stroke="{t['emerald']}" stroke-opacity="0.6" />
    <text x="135" y="64" text-anchor="middle" class="ah" fill="{t['text']}">Block 1</text>
    <text x="135" y="84" text-anchor="middle" class="as" fill="{t['cyan']}">71.6%</text>
    <rect x="182" y="38" width="74" height="62" rx="6" fill="{t['panel']}" stroke="{t['emerald']}" stroke-opacity="0.6" />
    <text x="219" y="64" text-anchor="middle" class="ah" fill="{t['text']}">Block 2</text>
    <text x="219" y="84" text-anchor="middle" class="as" fill="{t['cyan']}">67.8%</text>
    <rect x="266" y="38" width="78" height="62" rx="6" fill="{t['panel']}" stroke="{t['emerald']}" stroke-opacity="0.8" />
    <text x="305" y="64" text-anchor="middle" class="ah" fill="{t['text']}">Block 3</text>
    <text x="305" y="84" text-anchor="middle" class="as" fill="{t['emerald']}">43.1%</text>
    <text x="180" y="128" text-anchor="middle" class="as" fill="{t['muted']}">Multi-scale Mask M_1, M_2, M_3 Propagation</text>
  </g>
  <line x1="944" y1="98" x2="976" y2="98" stroke="{t['violet']}" stroke-width="2" marker-end="url(#arr-v)" />

  <!-- Stage 4: Classification Head -->
  <g transform="translate(978, 24)">
    <rect width="198" height="148" rx="8" fill="{t['surface']}" stroke="{t['violet']}" stroke-opacity="0.55" />
    <text x="14" y="24" class="at" fill="{t['violet']}">CLASSIFICATION HEAD</text>
    <text x="14" y="52" class="as" fill="{t['text']}">Mask-Norm Global Pool</text>
    <text x="14" y="74" class="as" fill="{t['muted']}">Linear (512 → 15)</text>
    <text x="14" y="96" class="as" fill="{t['muted']}">Softmax Probabilities</text>
    <text x="14" y="126" class="ah" fill="{t['emerald']}">15 SA-FARI Species</text>
  </g>

  <!-- Bottom 2x2 Detailed Sub-Diagrams (A-D) -->
  <!-- (A) Motion History Engine -->
  <g transform="translate(24, 196)">
    <rect width="564" height="220" rx="10" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="18" y="28" class="at" fill="{t['cyan']}">(A) MOTION HISTORY ENGINE (motion_engine.py)</text>
    <rect x="18" y="48" width="144" height="68" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="30" y="74" class="ah" fill="{t['text']}">Frame Diff</text>
    <text x="30" y="96" class="as" fill="{t['muted']}">|I_t - I_{{t-1}}|</text>
    <line x1="162" y1="82" x2="196" y2="82" stroke="{t['cyan']}" stroke-width="1.8" marker-end="url(#arr-c)" />
    <rect x="198" y="48" width="164" height="68" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="210" y="74" class="ah" fill="{t['text']}">EMA Einsum</text>
    <text x="210" y="96" class="as" fill="{t['muted']}">α=0.9 · W·diff</text>
    <line x1="362" y1="82" x2="396" y2="82" stroke="{t['cyan']}" stroke-width="1.8" marker-end="url(#arr-c)" />
    <rect x="398" y="48" width="148" height="68" rx="6" fill="{t['panel']}" stroke="{t['cyan']}" stroke-opacity="0.6" />
    <text x="410" y="74" class="ah" fill="{t['cyan']}">History H_t</text>
    <text x="410" y="96" class="as" fill="{t['muted']}">(B, 1, T, H, W)</text>
    <text x="18" y="148" class="as" fill="{t['text']}">R_t(x,y) = (1/C) Σ |I_t(c,x,y) - I_{{t-1}}(c,x,y)|</text>
    <text x="18" y="172" class="as" fill="{t['muted']}">H_t(x,y) = α·H_{{t-1}}(x,y) + (1-α)·R_t(x,y)  (Zero Optical Flow)</text>
  </g>

  <!-- (B) Adaptive Gate -->
  <g transform="translate(612, 196)">
    <rect width="564" height="220" rx="10" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="18" y="28" class="at" fill="{t['emerald']}">(B) ADAPTIVE GATE &amp; STE (adaptive_gate.py)</text>
    <rect x="18" y="48" width="148" height="68" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="30" y="74" class="ah" fill="{t['text']}">Local Stats</text>
    <text x="30" y="96" class="as" fill="{t['muted']}">μ_t, σ_t</text>
    <line x1="166" y1="82" x2="198" y2="82" stroke="{t['emerald']}" stroke-width="1.8" marker-end="url(#arr-e)" />
    <rect x="200" y="48" width="164" height="68" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="212" y="74" class="ah" fill="{t['text']}">Threshold + STE</text>
    <text x="212" y="96" class="as" fill="{t['muted']}">θ = μ + γ·σ</text>
    <line x1="364" y1="82" x2="396" y2="82" stroke="{t['emerald']}" stroke-width="1.8" marker-end="url(#arr-e)" />
    <rect x="398" y="48" width="148" height="68" rx="6" fill="{t['panel']}" stroke="{t['emerald']}" stroke-opacity="0.6" />
    <text x="410" y="74" class="ah" fill="{t['emerald']}">Binary Mask M</text>
    <text x="410" y="96" class="as" fill="{t['muted']}">(B, 1, T, H, W)</text>
    <text x="18" y="148" class="as" fill="{t['text']}">γ clamped to [0.6, 2.5] (filters ~73% ambient sensor/leaf noise)</text>
    <text x="18" y="172" class="as" fill="{t['amber']}">Idle Bypass: if mean(H_t) &lt; 0.0002 → calibrated idle logits (0 FLOPs)</text>
  </g>

  <!-- (C) Tiled Sparse 3D-CNN -->
  <g transform="translate(24, 436)">
    <rect width="564" height="220" rx="10" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="18" y="28" class="at" fill="{t['emerald']}">(C) TILED SPARSE 3D-CNN BACKBONE (sparse_conv.py)</text>
    <rect x="18" y="48" width="148" height="68" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="30" y="74" class="ah" fill="{t['text']}">8×8 Tile Gate</text>
    <text x="30" y="96" class="as" fill="{t['muted']}">Coverage &gt; 5%</text>
    <line x1="166" y1="82" x2="198" y2="82" stroke="{t['emerald']}" stroke-width="1.8" marker-end="url(#arr-e)" />
    <rect x="200" y="48" width="164" height="68" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="212" y="74" class="ah" fill="{t['text']}">Gather-Scatter</text>
    <text x="212" y="96" class="as" fill="{t['muted']}">Active tiles only</text>
    <line x1="364" y1="82" x2="396" y2="82" stroke="{t['emerald']}" stroke-width="1.8" marker-end="url(#arr-e)" />
    <rect x="398" y="48" width="148" height="68" rx="6" fill="{t['panel']}" stroke="{t['emerald']}" stroke-opacity="0.6" />
    <text x="410" y="74" class="ah" fill="{t['emerald']}">Feature Maps</text>
    <text x="410" y="96" class="as" fill="{t['muted']}">512 ch @ B3</text>
    <text x="18" y="148" class="as" fill="{t['text']}">Dual Fast-Paths: 100% Active → Dense | 0% Active → Zero Tensor</text>
    <text x="18" y="172" class="as" fill="{t['muted']}">Overall Compute: 2.042 GFLOPs (-39.2% vs Dense 3D-ResNet18)</text>
  </g>

  <!-- (D) Classification Head -->
  <g transform="translate(612, 436)">
    <rect width="564" height="220" rx="10" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="18" y="28" class="at" fill="{t['violet']}">(D) CLASSIFICATION HEAD (dmg3d_model.py)</text>
    <rect x="18" y="48" width="156" height="68" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="30" y="74" class="ah" fill="{t['text']}">Mask-Norm GAP</text>
    <text x="30" y="96" class="as" fill="{t['muted']}">Σ x / (Vol(M_3)+ε)</text>
    <line x1="174" y1="82" x2="206" y2="82" stroke="{t['violet']}" stroke-width="1.8" marker-end="url(#arr-v)" />
    <rect x="208" y="48" width="156" height="68" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="220" y="74" class="ah" fill="{t['text']}">Linear + Softmax</text>
    <text x="220" y="96" class="as" fill="{t['muted']}">15 Wildlife Classes</text>
    <line x1="364" y1="82" x2="396" y2="82" stroke="{t['violet']}" stroke-width="1.8" marker-end="url(#arr-v)" />
    <rect x="398" y="48" width="148" height="68" rx="6" fill="{t['panel']}" stroke="{t['violet']}" stroke-opacity="0.6" />
    <text x="410" y="72" class="ah" fill="{t['emerald']}">Alouatta_seniculus</text>
    <text x="410" y="94" class="as" fill="{t['muted']}">Tapirus_bairdii ...</text>
    <text x="18" y="148" class="as" fill="{t['text']}">Prevents feature dilution when foreground occupies small frame area</text>
    <text x="18" y="172" class="as" fill="{t['muted']}">Top-1 Test Accuracy: 80.97% across 3,809 SA-FARI test clips</text>
  </g>
</svg>
"""


def render_flowchart(t: dict[str, str]) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 540" width="900" height="540" role="img" aria-labelledby="fc-t fc-d">
  <title id="fc-t">DMG-3D Execution Flowchart</title>
  <desc id="fc-d">Step-by-step execution flowchart with Idle Bypass decision diamond and TiledSparseConv3D stages.</desc>
  <defs>
    <marker id="fc-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{t['cyan']}" />
    </marker>
    <style>
      .fh {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 13px; font-weight: 700; }}
      .fs {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; }}
    </style>
  </defs>
  <rect width="900" height="540" rx="10" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="899" height="539" rx="9.5" fill="none" stroke="{t['border']}" />

  <!-- Input -->
  <rect x="270" y="20" width="360" height="44" rx="6" fill="{t['surface']}" stroke="{t['border']}" />
  <text x="450" y="47" text-anchor="middle" class="fh" fill="{t['text']}">Raw Clip: (B, 3, 16, 112, 112)</text>
  <line x1="450" y1="64" x2="450" y2="88" stroke="{t['cyan']}" stroke-width="1.8" marker-end="url(#fc-arr)" />

  <!-- Motion Engine -->
  <rect x="270" y="90" width="360" height="48" rx="6" fill="{t['surface']}" stroke="{t['cyan']}" stroke-opacity="0.6" />
  <text x="450" y="112" text-anchor="middle" class="fh" fill="{t['cyan']}">In-VRAM Motion Engine (Diff + EMA)</text>
  <text x="450" y="129" text-anchor="middle" class="fs" fill="{t['muted']}">Global Energy Score S_t</text>
  <line x1="450" y1="138" x2="450" y2="162" stroke="{t['cyan']}" stroke-width="1.8" marker-end="url(#fc-arr)" />

  <!-- Decision Diamond -->
  <polygon points="450,164 560,196 450,228 340,196" fill="{t['panel']}" stroke="{t['amber']}" stroke-width="1.6" />
  <text x="450" y="200" text-anchor="middle" class="fs" fill="{t['amber']}">S_t &lt; ε_idle ?</text>

  <!-- Idle Exit -->
  <line x1="340" y1="196" x2="210" y2="196" stroke="{t['amber']}" stroke-width="1.8" />
  <text x="275" y="188" text-anchor="middle" class="fs" fill="{t['amber']}">YES</text>
  <rect x="30" y="172" width="180" height="48" rx="6" fill="{t['surface']}" stroke="{t['amber']}" />
  <text x="120" y="195" text-anchor="middle" class="fh" fill="{t['amber']}">Idle Bypass</text>
  <text x="120" y="212" text-anchor="middle" class="fs" fill="{t['muted']}">0-FLOP Exit</text>

  <!-- Active Path -->
  <line x1="450" y1="228" x2="450" y2="254" stroke="{t['cyan']}" stroke-width="1.8" marker-end="url(#fc-arr)" />
  <text x="470" y="245" class="fs" fill="{t['emerald']}">NO</text>

  <rect x="270" y="256" width="360" height="42" rx="6" fill="{t['surface']}" stroke="{t['border']}" />
  <text x="450" y="282" text-anchor="middle" class="fh" fill="{t['text']}">3D Stem (Dense, C=64) + Adaptive Gate (STE)</text>
  <line x1="450" y1="298" x2="450" y2="322" stroke="{t['cyan']}" stroke-width="1.8" marker-end="url(#fc-arr)" />

  <rect x="270" y="324" width="360" height="42" rx="6" fill="{t['surface']}" stroke="{t['emerald']}" stroke-opacity="0.6" />
  <text x="450" y="350" text-anchor="middle" class="fh" fill="{t['emerald']}">TiledSparseConv3D: B1 (71.6%) → B2 (67.8%) → B3 (43.1%)</text>
  <line x1="450" y1="366" x2="450" y2="390" stroke="{t['cyan']}" stroke-width="1.8" marker-end="url(#fc-arr)" />

  <rect x="270" y="392" width="360" height="42" rx="6" fill="{t['surface']}" stroke="{t['violet']}" stroke-opacity="0.6" />
  <text x="450" y="418" text-anchor="middle" class="fh" fill="{t['text']}">Mask-Normalized Global Pool</text>
  <line x1="450" y1="434" x2="450" y2="458" stroke="{t['cyan']}" stroke-width="1.8" marker-end="url(#fc-arr)" />

  <rect x="270" y="460" width="360" height="46" rx="6" fill="{t['panel']}" stroke="{t['violet']}" />
  <text x="450" y="488" text-anchor="middle" class="fh" fill="{t['violet']}">Linear Classifier → 15 Wildlife Species</text>
</svg>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for theme_name, t in THEMES.items():
        (OUT_DIR / f"dmg3d-architecture-{theme_name}.svg").write_text(render_architecture(t), encoding="utf-8")
        (OUT_DIR / f"dmg3d-flowchart-{theme_name}.svg").write_text(render_flowchart(t), encoding="utf-8")
    print("Generated 4 advanced architecture & flowchart SVGs.")


if __name__ == "__main__":
    main()
