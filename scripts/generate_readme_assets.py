"""
DMG-3D Research Showcase SVG Asset Generator (Python Standard Library Only).

Generates deterministic, theme-aware (dark & light) SVG assets under assets/readme/:
- banners/title-{dark,light}.svg (1200x200)
- statistics/stats-{dark,light}.svg (1200x120)
- cards/nav-01..04-{dark,light}.svg (560x104)
- illustrations/motion-gating-{dark,light}.svg (1200x150)
- architecture/dmg3d-architecture-{dark,light}.svg (1200x520)
- charts/benchmark-{dark,light}.svg (1200x280)
"""

from __future__ import annotations

import html
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "readme"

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
        "border": "rgba(15,23,42,0.14)",
    },
}


def render_banner(t: dict[str, str]) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 200" width="1200" height="200" role="img" aria-labelledby="dmg-title dmg-desc">
  <title id="dmg-title">Extended Differential Motion-Gated 3D-CNN (DMG-3D)</title>
  <desc id="dmg-desc">A Compute-Efficient Motion-Gated Architecture for Wildlife Video Classification — Final Year Project Phase 1.</desc>
  <defs>
    <style>
      .tag {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 11px; font-weight: 700; letter-spacing: 2px; }}
      .h1 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 34px; font-weight: 700; letter-spacing: -0.5px; }}
      .sub {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 15.5px; }}
    </style>
  </defs>
  <rect width="1200" height="200" rx="12" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="1199" height="199" rx="11.5" fill="none" stroke="{t['border']}" />
  <rect x="0" y="24" width="4" height="152" rx="2" fill="{t['cyan']}" />

  <g transform="translate(52, 0)">
    <text x="0" y="50" class="tag" fill="{t['cyan']}">FINAL YEAR PROJECT · PHASE 1 · WILDLIFE VIDEO CLASSIFICATION</text>
    <text x="0" y="96" class="h1" fill="{t['text']}">Extended Differential Motion-Gated 3D-CNN (DMG-3D)</text>
    <text x="0" y="132" class="sub" fill="{t['muted']}">A Compute-Efficient Motion-Gated Architecture for Wildlife Video Classification</text>
    <text x="0" y="164" class="tag" fill="{t['emerald']}">IN-VRAM MOTION ENGINE · ADAPTIVE GATE · TILED SPARSE 3D-CNN</text>
  </g>

  <g transform="translate(1010, 38)" fill="none">
    <rect x="0" y="18" width="80" height="62" rx="6" fill="{t['surface']}" stroke="{t['muted']}" stroke-opacity="0.45" />
    <rect x="14" y="10" width="80" height="62" rx="6" fill="{t['surface']}" stroke="{t['cyan']}" stroke-opacity="0.7" />
    <rect x="28" y="2" width="80" height="62" rx="6" fill="{t['surface']}" stroke="{t['emerald']}" stroke-width="1.6" />
    <rect x="46" y="18" width="28" height="24" rx="3" fill="{t['cyan']}" fill-opacity="0.28" stroke="{t['cyan']}" />
    <text x="64" y="106" text-anchor="middle" class="tag" fill="{t['muted']}">MASK M</text>
  </g>
</svg>
"""


def render_stats(t: dict[str, str]) -> str:
    cards = [
        ("TOP-1 TEST ACCURACY", "80.97%", "SA-FARI 15-class (3,809 clips)", t["emerald"]),
        ("INFERENCE COMPUTE", "2.04 GFLOPs", "-39.2% vs Dense 3D-ResNet18", t["cyan"]),
        ("CURATED BENCHMARK", "15 Species", "648 videos · 28,655 clips", t["emerald"]),
        ("MODEL PARAMETERS", "14.15M", "694 FPS GPU throughput", t["cyan"]),
    ]
    blocks = []
    for i, (lbl, val, sub, acc) in enumerate(cards):
        x = 24 + i * 292
        blocks.append(
            f"""  <g transform="translate({x}, 16)">
    <rect width="276" height="88" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
    <rect x="0" y="16" width="3.5" height="56" rx="1.75" fill="{acc}" />
    <text x="18" y="26" class="s-lbl" fill="{t['muted']}">{html.escape(lbl)}</text>
    <text x="18" y="56" class="s-val" fill="{t['text']}">{html.escape(val)}</text>
    <text x="18" y="75" class="s-sub" fill="{acc}">{html.escape(sub)}</text>
  </g>"""
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 120" width="1200" height="120" role="img" aria-labelledby="rs-title rs-desc">
  <title id="rs-title">DMG-3D Verified Experimental Metrics</title>
  <desc id="rs-desc">Recorded benchmark metrics from dmg3d_metrics.json and benchmark_results.yaml.</desc>
  <defs>
    <style>
      .s-lbl {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 1.4px; }}
      .s-val {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 25px; font-weight: 700; }}
      .s-sub {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 11.5px; font-weight: 500; }}
    </style>
  </defs>
  <rect width="1200" height="120" rx="10" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="1199" height="119" rx="9.5" fill="none" stroke="{t['border']}" />
{chr(10).join(blocks)}
</svg>
"""


NAV_CARDS = [
    ("01", "Architecture & Motion Gating", "Motion History Engine, Adaptive Gate, Idle Bypass & Sparse 3D-CNN", "cyan"),
    ("02", "Experimental Results", "15-species benchmark, per-class F1, and layer-wise sparsity", "emerald"),
    ("03", "Research Output Gallery", "Confusion matrices, training curves, ponder maps & hardware plots", "cyan"),
    ("04", "Reproducibility & Setup", "Environment setup, training, evaluation, and Streamlit demo", "emerald"),
]


def render_nav_card(num: str, title: str, desc: str, acc_key: str, t: dict[str, str]) -> str:
    acc = t[acc_key]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 104" width="560" height="104" role="img" aria-labelledby="nv-title nv-desc">
  <title id="nv-title">{num} / {html.escape(title)}</title>
  <desc id="nv-desc">{html.escape(desc)}</desc>
  <defs>
    <style>
      .n-num {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 11px; font-weight: 700; letter-spacing: 1.5px; }}
      .n-h {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 17px; font-weight: 600; }}
      .n-p {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12.5px; }}
    </style>
  </defs>
  <rect x="0.5" y="0.5" width="559" height="103" rx="10" fill="{t['surface']}" stroke="{t['border']}" />
  <rect x="0" y="16" width="3.5" height="72" rx="1.75" fill="{acc}" />
  <text x="22" y="30" class="n-num" fill="{acc}">SECTION {num}</text>
  <text x="22" y="56" class="n-h" fill="{t['text']}">{html.escape(title)}</text>
  <text x="22" y="80" class="n-p" fill="{t['muted']}">{html.escape(desc)}</text>
</svg>
"""


def render_motion_illustration(t: dict[str, str]) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 150" width="1200" height="150" role="img" aria-labelledby="mg-title mg-desc">
  <title id="mg-title">Conceptual Differential Motion Gating Pipeline</title>
  <desc id="mg-desc">Conceptual illustration of frame differencing, EMA motion history, adaptive thresholding, and binary motion mask generation.</desc>
  <defs>
    <style>
      .m-lbl {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 11px; font-weight: 700; letter-spacing: 1.2px; }}
      .m-sub {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12px; }}
      .pulse {{ animation: mPulse 3.5s ease-in-out infinite; }}
      @keyframes mPulse {{ 0%, 100% {{ opacity: 0.45; }} 50% {{ opacity: 1; }} }}
      @media (prefers-reduced-motion: reduce) {{ .pulse {{ animation: none; opacity: 0.85; }} }}
    </style>
  </defs>
  <rect width="1200" height="150" rx="10" fill="{t['surface']}" stroke="{t['border']}" />
  <g transform="translate(36, 28)">
    <rect width="230" height="94" rx="8" fill="{t['bg']}" stroke="{t['border']}" />
    <text x="18" y="30" class="m-lbl" fill="{t['cyan']}">1. FRAME DIFFERENCE</text>
    <text x="18" y="54" class="m-sub" fill="{t['text']}">R_t = mean_c |I_t - I_{{t-1}}|</text>
    <text x="18" y="76" class="m-sub" fill="{t['muted']}">Zero optical flow overhead</text>
  </g>
  <line x1="274" y1="75" x2="314" y2="75" stroke="{t['cyan']}" stroke-width="2" class="pulse" />
  <g transform="translate(322, 28)">
    <rect width="240" height="94" rx="8" fill="{t['bg']}" stroke="{t['border']}" />
    <text x="18" y="30" class="m-lbl" fill="{t['emerald']}">2. EMA HISTORY (H_t)</text>
    <text x="18" y="54" class="m-sub" fill="{t['text']}">H_t = a*H_{{t-1}} + (1-a)*R_t</text>
    <text x="18" y="76" class="m-sub" fill="{t['muted']}">Retains paused animal contour</text>
  </g>
  <line x1="570" y1="75" x2="610" y2="75" stroke="{t['emerald']}" stroke-width="2" class="pulse" />
  <g transform="translate(618, 28)">
    <rect width="250" height="94" rx="8" fill="{t['bg']}" stroke="{t['border']}" />
    <text x="18" y="30" class="m-lbl" fill="{t['cyan']}">3. ADAPTIVE GATE (STE)</text>
    <text x="18" y="54" class="m-sub" fill="{t['text']}">theta_t = mu_t + gamma * sigma_t</text>
    <text x="18" y="76" class="m-sub" fill="{t['muted']}">Filters ambient leaf/sensor noise</text>
  </g>
  <line x1="876" y1="75" x2="916" y2="75" stroke="{t['cyan']}" stroke-width="2" class="pulse" />
  <g transform="translate(924, 28)">
    <rect width="240" height="94" rx="8" fill="{t['bg']}" stroke="{t['emerald']}" stroke-opacity="0.6" />
    <text x="18" y="30" class="m-lbl" fill="{t['emerald']}">4. BINARY MASK (M)</text>
    <text x="18" y="54" class="m-sub" fill="{t['text']}">8x8 Tile Coverage &gt; 5%</text>
    <text x="18" y="76" class="m-sub" fill="{t['muted']}">Gates TiledSparseConv3D</text>
  </g>
</svg>
"""


def render_architecture(t: dict[str, str]) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 460" width="1200" height="460" role="img" aria-labelledby="ar-title ar-desc">
  <title id="ar-title">DMG-3D Complete System Architecture</title>
  <desc id="ar-desc">End-to-end architecture: Input Video Clip, Motion Gating Front End (Motion History Engine, Adaptive Gate, Idle Bypass), 3D-CNN Backbone (Stem + TiledSparseConv3D Blocks 1-3), and Classification Head.</desc>
  <defs>
    <style>
      .a-h {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 14px; font-weight: 700; }}
      .a-t {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 1px; }}
      .a-s {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 11.5px; }}
    </style>
  </defs>
  <rect width="1200" height="460" rx="12" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="1199" height="459" rx="11.5" fill="none" stroke="{t['border']}" />

  <!-- Top Pipeline -->
  <g transform="translate(28, 24)">
    <rect width="150" height="124" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="14" y="26" class="a-t" fill="{t['cyan']}">INPUT CLIP</text>
    <text x="14" y="50" class="a-s" fill="{t['text']}">(B, 3, 16, 112, 112)</text>
    <text x="14" y="72" class="a-s" fill="{t['muted']}">Wildlife RGB</text>
    <text x="14" y="90" class="a-s" fill="{t['muted']}">Video Frames</text>
  </g>
  <line x1="178" y1="86" x2="210" y2="86" stroke="{t['cyan']}" stroke-width="2" />

  <g transform="translate(210, 24)">
    <rect width="340" height="124" rx="8" fill="{t['surface']}" stroke="{t['cyan']}" stroke-opacity="0.5" />
    <text x="16" y="26" class="a-t" fill="{t['cyan']}">MOTION GATING FRONT END</text>
    <rect x="16" y="40" width="144" height="66" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="26" y="62" class="a-h" fill="{t['text']}">Motion Engine</text>
    <text x="26" y="82" class="a-s" fill="{t['muted']}">Diff + EMA (H_t)</text>
    <rect x="176" y="40" width="148" height="66" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="186" y="62" class="a-h" fill="{t['text']}">Adaptive Gate</text>
    <text x="186" y="82" class="a-s" fill="{t['muted']}">STE Binary Mask M</text>
  </g>
  <line x1="550" y1="86" x2="582" y2="86" stroke="{t['emerald']}" stroke-width="2" />

  <g transform="translate(582, 24)">
    <rect width="350" height="124" rx="8" fill="{t['surface']}" stroke="{t['emerald']}" stroke-opacity="0.5" />
    <text x="16" y="26" class="a-t" fill="{t['emerald']}">3D-CNN BACKBONE (TILED SPARSE)</text>
    <rect x="16" y="40" width="74" height="66" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="53" y="68" text-anchor="middle" class="a-h" fill="{t['text']}">Stem</text>
    <text x="53" y="86" text-anchor="middle" class="a-s" fill="{t['muted']}">C=64</text>
    <rect x="98" y="40" width="74" height="66" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="135" y="68" text-anchor="middle" class="a-h" fill="{t['text']}">B1</text>
    <text x="135" y="86" text-anchor="middle" class="a-s" fill="{t['cyan']}">71.6%</text>
    <rect x="180" y="40" width="74" height="66" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="217" y="68" text-anchor="middle" class="a-h" fill="{t['text']}">B2</text>
    <text x="217" y="86" text-anchor="middle" class="a-s" fill="{t['cyan']}">67.8%</text>
    <rect x="262" y="40" width="74" height="66" rx="6" fill="{t['panel']}" stroke="{t['border']}" />
    <text x="299" y="68" text-anchor="middle" class="a-h" fill="{t['text']}">B3</text>
    <text x="299" y="86" text-anchor="middle" class="a-s" fill="{t['emerald']}">43.1%</text>
  </g>
  <line x1="932" y1="86" x2="964" y2="86" stroke="{t['violet']}" stroke-width="2" />

  <g transform="translate(964, 24)">
    <rect width="208" height="124" rx="8" fill="{t['surface']}" stroke="{t['violet']}" stroke-opacity="0.5" />
    <text x="16" y="26" class="a-t" fill="{t['violet']}">CLASSIFICATION HEAD</text>
    <text x="16" y="54" class="a-s" fill="{t['text']}">Mask-Norm Global Pool</text>
    <text x="16" y="76" class="a-s" fill="{t['muted']}">Linear + Softmax</text>
    <text x="16" y="98" class="a-h" fill="{t['emerald']}">15 Wildlife Species</text>
  </g>

  <!-- Bottom 4 Sub-Module Details -->
  <g transform="translate(28, 178)">
    <rect width="272" height="254" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="16" y="28" class="a-t" fill="{t['cyan']}">(A) MOTION HISTORY ENGINE</text>
    <text x="16" y="56" class="a-s" fill="{t['text']}">1. Frame Difference: |I_t - I_{{t-1}}|</text>
    <text x="16" y="80" class="a-s" fill="{t['text']}">2. Lower-triangular EMA einsum</text>
    <text x="16" y="104" class="a-s" fill="{t['muted']}">Output: H_t (B, 1, T, H, W)</text>
    <text x="16" y="138" class="a-s" fill="{t['muted']}">Source: motion_engine.py</text>
  </g>

  <g transform="translate(318, 178)">
    <rect width="272" height="254" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="16" y="28" class="a-t" fill="{t['emerald']}">(B) ADAPTIVE GATE &amp; BYPASS</text>
    <text x="16" y="56" class="a-s" fill="{t['text']}">1. Local stats: mu_t, sigma_t</text>
    <text x="16" y="80" class="a-s" fill="{t['text']}">2. Threshold: theta = mu + gamma*sigma</text>
    <text x="16" y="104" class="a-s" fill="{t['text']}">3. STE binary mask M</text>
    <text x="16" y="128" class="a-s" fill="{t['cyan']}">4. Idle Bypass if S_t &lt; eps_idle</text>
    <text x="16" y="162" class="a-s" fill="{t['muted']}">Source: adaptive_gate.py, idle_bypass.py</text>
  </g>

  <g transform="translate(608, 178)">
    <rect width="272" height="254" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="16" y="28" class="a-t" fill="{t['cyan']}">(C) TILED SPARSE 3D-CNN</text>
    <text x="16" y="56" class="a-s" fill="{t['text']}">1. 8x8 spatial tile coverage &gt; 5%</text>
    <text x="16" y="80" class="a-s" fill="{t['text']}">2. Dense / Zero / Gather-Scatter</text>
    <text x="16" y="104" class="a-s" fill="{t['muted']}">3. MaxPool mask downsampling</text>
    <text x="16" y="138" class="a-s" fill="{t['muted']}">Source: sparse_conv.py</text>
  </g>

  <g transform="translate(898, 178)">
    <rect width="274" height="254" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="16" y="28" class="a-t" fill="{t['violet']}">(D) CLASSIFICATION HEAD</text>
    <text x="16" y="56" class="a-s" fill="{t['text']}">1. Mask-normalized GAP over T,H,W</text>
    <text x="16" y="80" class="a-s" fill="{t['text']}">2. Linear classifier (15 classes)</text>
    <text x="16" y="104" class="a-s" fill="{t['muted']}">3. Softmax species probabilities</text>
    <text x="16" y="138" class="a-s" fill="{t['muted']}">Source: dmg3d_model.py</text>
  </g>
</svg>
"""


def render_benchmark_chart(t: dict[str, str]) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 240" width="1200" height="240" role="img" aria-labelledby="bc-title bc-desc">
  <title id="bc-title">DMG-3D vs Baselines Benchmark Comparison</title>
  <desc id="bc-desc">Comparison of Top-1 Test Accuracy and Inference GFLOPs across DMG-3D, Dense 3D-ResNet18, and DynConv-3D.</desc>
  <defs>
    <style>
      .b-h {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 11px; font-weight: 700; letter-spacing: 1.4px; }}
      .b-l {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12.5px; font-weight: 600; }}
      .b-v {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; font-weight: 700; }}
    </style>
  </defs>
  <rect width="1200" height="240" rx="10" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="1199" height="239" rx="9.5" fill="none" stroke="{t['border']}" />

  <!-- Left: Top-1 Test Accuracy -->
  <g transform="translate(24, 20)">
    <rect width="564" height="200" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="20" y="28" class="b-h" fill="{t['muted']}">TOP-1 TEST ACCURACY (%) — HIGHER IS BETTER</text>

    <text x="20" y="68" class="b-l" fill="{t['text']}">DMG-3D (Proposed)</text>
    <rect x="180" y="54" width="280" height="18" rx="4" fill="{t['emerald']}" />
    <text x="470" y="68" class="b-v" fill="{t['emerald']}">80.97%</text>

    <text x="20" y="112" class="b-l" fill="{t['text']}">Dense 3D-ResNet18</text>
    <rect x="180" y="98" width="279" height="18" rx="4" fill="{t['cyan']}" />
    <text x="469" y="112" class="b-v" fill="{t['cyan']}">80.89%</text>

    <text x="20" y="156" class="b-l" fill="{t['text']}">DynConv-3D</text>
    <rect x="180" y="142" width="226" height="18" rx="4" fill="{t['muted']}" />
    <text x="416" y="156" class="b-v" fill="{t['muted']}">65.57%</text>
  </g>

  <!-- Right: Inference GFLOPs -->
  <g transform="translate(612, 20)">
    <rect width="564" height="200" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
    <text x="20" y="28" class="b-h" fill="{t['muted']}">INFERENCE GFLOPS — LOWER IS BETTER</text>

    <text x="20" y="68" class="b-l" fill="{t['text']}">DMG-3D (Proposed)</text>
    <rect x="180" y="54" width="182" height="18" rx="4" fill="{t['emerald']}" />
    <text x="372" y="68" class="b-v" fill="{t['emerald']}">2.04 GFLOPs (-39.2%)</text>

    <text x="20" y="112" class="b-l" fill="{t['text']}">DynConv-3D</text>
    <rect x="180" y="98" width="215" height="18" rx="4" fill="{t['muted']}" />
    <text x="405" y="112" class="b-v" fill="{t['muted']}">2.41 GFLOPs (-28.2%)</text>

    <text x="20" y="156" class="b-l" fill="{t['text']}">Dense 3D-ResNet18</text>
    <rect x="180" y="142" width="300" height="18" rx="4" fill="{t['cyan']}" />
    <text x="490" y="156" class="b-v" fill="{t['cyan']}">3.36 GFLOPs</text>
  </g>
</svg>
"""


def main() -> None:
    for sub in ("banners", "statistics", "cards", "illustrations", "architecture", "charts"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    count = 0
    for theme_name, t in THEMES.items():
        (OUT_DIR / "banners" / f"title-{theme_name}.svg").write_text(render_banner(t), encoding="utf-8")
        (OUT_DIR / "statistics" / f"stats-{theme_name}.svg").write_text(render_stats(t), encoding="utf-8")
        (OUT_DIR / "illustrations" / f"motion-gating-{theme_name}.svg").write_text(
            render_motion_illustration(t), encoding="utf-8"
        )
        (OUT_DIR / "architecture" / f"dmg3d-architecture-{theme_name}.svg").write_text(
            render_architecture(t), encoding="utf-8"
        )
        (OUT_DIR / "charts" / f"benchmark-{theme_name}.svg").write_text(
            render_benchmark_chart(t), encoding="utf-8"
        )
        count += 5
        for num, title, desc, acc_key in NAV_CARDS:
            (OUT_DIR / "cards" / f"nav-{num}-{theme_name}.svg").write_text(
                render_nav_card(num, title, desc, acc_key, t), encoding="utf-8"
            )
            count += 1
    print(f"Generated {count} DMG-3D research documentation SVGs.")


if __name__ == "__main__":
    main()
