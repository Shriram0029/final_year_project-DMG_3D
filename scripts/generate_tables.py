"""
DMG-3D Scientific SVG Tables Generator (Python Standard Library Only).

Generates theme-aware (dark & light) SVG tables under assets/readme/tables/:
- benchmark-table-{dark,light}.svg (1200x210)
- per-class-table-{dark,light}.svg (1200x610)
- sparsity-table-{dark,light}.svg (1200x260)
"""

from __future__ import annotations

import html
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "readme" / "tables"

THEMES = {
    "dark": {
        "bg": "#0B1120",
        "surface": "#111827",
        "alt": "#162032",
        "highlight": "#0F292E",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "cyan": "#06B6D4",
        "emerald": "#10B981",
        "red": "#F87171",
        "border": "rgba(248,250,252,0.12)",
        "bar_bg": "rgba(248,250,252,0.10)",
    },
    "light": {
        "bg": "#FFFFFF",
        "surface": "#F8FAFC",
        "alt": "#F1F5F9",
        "highlight": "#ECFDF5",
        "text": "#0F172A",
        "muted": "#475569",
        "cyan": "#0284C7",
        "emerald": "#059669",
        "red": "#DC2626",
        "border": "rgba(15,23,42,0.12)",
        "bar_bg": "rgba(15,23,42,0.08)",
    },
}


def render_benchmark_table(t: dict[str, str]) -> str:
    rows = [
        ("Dense 3D-ResNet18", "None (100% Dense)", "80.89%", "0.7708", "0.8112", "73.94%", "3.356 GFLOPs", "0.0%", "780 FPS", False),
        ("DynConv-3D (CVPR 2020)", "Learned Feature Mask", "72.40%", "0.6891", "0.7180", "69.12%", "2.410 GFLOPs", "-28.2%", "520 FPS", False),
        ("DMG-3D (Proposed)", "Differential Motion Gate", "80.97%", "0.7609", "0.7992", "78.81%", "2.042 GFLOPs", "-39.2%", "694 FPS", True),
    ]
    row_svg = []
    for i, (m, g, acc, mf1, wf1, pval, gf, sav, fps, is_prop) in enumerate(rows):
        y = 52 + i * 48
        fill = t["highlight"] if is_prop else (t["surface"] if i % 2 == 0 else t["alt"])
        tc = t["emerald"] if is_prop else t["text"]
        row_svg.append(
            f'<rect x="16" y="{y}" width="1168" height="44" rx="6" fill="{fill}" />'
            f'<text x="32" y="{y+27}" class="c-b" fill="{tc}">{html.escape(m)}</text>'
            f'<text x="240" y="{y+27}" class="c-m" fill="{t["muted"]}">{html.escape(g)}</text>'
            f'<text x="445" y="{y+27}" text-anchor="end" class="c-b" fill="{tc}">{acc}</text>'
            f'<text x="545" y="{y+27}" text-anchor="end" class="c-m" fill="{t["text"]}">{mf1}</text>'
            f'<text x="645" y="{y+27}" text-anchor="end" class="c-m" fill="{t["text"]}">{wf1}</text>'
            f'<text x="745" y="{y+27}" text-anchor="end" class="c-m" fill="{tc}">{pval}</text>'
            f'<text x="875" y="{y+27}" text-anchor="end" class="c-b" fill="{tc}">{gf}</text>'
            f'<text x="985" y="{y+27}" text-anchor="end" class="c-b" fill="{tc}">{sav}</text>'
            f'<text x="1150" y="{y+27}" text-anchor="end" class="c-m" fill="{t["text"]}">{fps}</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 210" width="1200" height="210" role="img" aria-labelledby="bt-t bt-d">
  <title id="bt-t">Overall System Benchmark (15 Wildlife Species)</title>
  <desc id="bt-d">Comparison of Dense 3D-ResNet18, DynConv-3D, and DMG-3D.</desc>
  <defs><style>
    .c-h {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 0.8px; }}
    .c-b {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 13px; font-weight: 700; }}
    .c-m {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12.5px; font-weight: 500; }}
  </style></defs>
  <rect width="1200" height="210" rx="10" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="1199" height="209" rx="9.5" fill="none" stroke="{t['border']}" />
  <text x="32" y="34" class="c-h" fill="{t['muted']}">MODEL</text>
  <text x="240" y="34" class="c-h" fill="{t['muted']}">GATING PARADIGM</text>
  <text x="445" y="34" text-anchor="end" class="c-h" fill="{t['muted']}">TOP-1 ACC</text>
  <text x="545" y="34" text-anchor="end" class="c-h" fill="{t['muted']}">MACRO F1</text>
  <text x="645" y="34" text-anchor="end" class="c-h" fill="{t['muted']}">WT F1</text>
  <text x="745" y="34" text-anchor="end" class="c-h" fill="{t['muted']}">PEAK VAL</text>
  <text x="875" y="34" text-anchor="end" class="c-h" fill="{t['muted']}">GFLOPS</text>
  <text x="985" y="34" text-anchor="end" class="c-h" fill="{t['muted']}">SAVED</text>
  <text x="1150" y="34" text-anchor="end" class="c-h" fill="{t['muted']}">THROUGHPUT</text>
  {chr(10).join(row_svg)}
</svg>
"""


PER_CLASS = [
    ("Alouatta_seniculus", "Red Howler Monkey", "444", "100.00%", "100.00%", "0.00%", "0"),
    ("Crypturellus_soui", "Little Tinamou", "290", "42.75%", "89.67%", "+46.92 pp", "+"),
    ("Tapirus_bairdii", "Baird's Tapir", "189", "58.13%", "84.51%", "+26.38 pp", "+"),
    ("Tayassu_pecari", "White-lipped Peccary", "199", "64.14%", "76.89%", "+12.75 pp", "+"),
    ("Ortalis_cinereiceps", "Grey-headed Chachalaca", "150", "75.49%", "87.98%", "+12.49 pp", "+"),
    ("Crax_blumenbachii", "Red-billed Curassow", "189", "67.50%", "69.06%", "+1.56 pp", "+"),
    ("Potos_flavus", "Kinkajou", "210", "87.58%", "87.71%", "+0.13 pp", "+"),
    ("Cuniculus_paca", "Lowland Paca", "185", "84.28%", "81.57%", "-2.71 pp", "-"),
    ("Gorilla_gorilla", "Western Gorilla", "264", "88.49%", "84.99%", "-3.50 pp", "-"),
    ("Alouatta_caraya", "Black Howler Monkey", "332", "90.55%", "83.59%", "-6.96 pp", "-"),
    ("Vulpes_vulpes", "Red Fox", "596", "99.55%", "86.92%", "-12.63 pp", "-"),
    ("Bos_taurus", "Cattle", "444", "99.55%", "88.98%", "-10.57 pp", "-"),
    ("Aramides_cajaneus", "Grey-cowled Wood Rail", "243", "53.88%", "35.12%", "-18.76 pp", "-"),
    ("Penelope_jacquacu", "Spix's Guan", "112", "66.67%", "36.73%", "-29.94 pp", "-"),
    ("Odontophorus_gujanensis", "Marbled Wood Quail", "252", "77.59%", "47.64%", "-29.95 pp", "-"),
]


def render_per_class_table(t: dict[str, str]) -> str:
    row_svg = []
    for i, (sci, com, sup, base, dmg, delta, sign) in enumerate(PER_CLASS):
        y = 48 + i * 36
        fill = t["surface"] if i % 2 == 0 else t["alt"]
        dc = t["emerald"] if sign == "+" else (t["red"] if sign == "-" else t["muted"])
        row_svg.append(
            f'<rect x="16" y="{y}" width="1168" height="32" rx="4" fill="{fill}" />'
            f'<text x="32" y="{y+21}" class="c-b" fill="{t["text"]}">{html.escape(sci)}</text>'
            f'<text x="310" y="{y+21}" class="c-m" fill="{t["muted"]}">{html.escape(com)}</text>'
            f'<text x="580" y="{y+21}" text-anchor="end" class="c-m" fill="{t["text"]}">{sup}</text>'
            f'<text x="740" y="{y+21}" text-anchor="end" class="c-m" fill="{t["text"]}">{base}</text>'
            f'<text x="920" y="{y+21}" text-anchor="end" class="c-b" fill="{t["text"]}">{dmg}</text>'
            f'<text x="1150" y="{y+21}" text-anchor="end" class="c-b" fill="{dc}">{html.escape(delta)}</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 600" width="1200" height="600" role="img" aria-labelledby="pc-t pc-d">
  <title id="pc-t">Full Per-Class Classification Breakdown (15 Species)</title>
  <desc id="pc-d">Per-class F1 comparison between Dense Baseline and DMG-3D across 3,809 test clips.</desc>
  <defs><style>
    .c-h {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 0.8px; }}
    .c-b {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12.5px; font-weight: 600; }}
    .c-m {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12.5px; font-weight: 400; }}
  </style></defs>
  <rect width="1200" height="600" rx="10" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="1199" height="599" rx="9.5" fill="none" stroke="{t['border']}" />
  <text x="32" y="30" class="c-h" fill="{t['muted']}">SPECIES (SCIENTIFIC)</text>
  <text x="310" y="30" class="c-h" fill="{t['muted']}">COMMON NAME</text>
  <text x="580" y="30" text-anchor="end" class="c-h" fill="{t['muted']}">SUPPORT</text>
  <text x="740" y="30" text-anchor="end" class="c-h" fill="{t['muted']}">BASELINE F1</text>
  <text x="920" y="30" text-anchor="end" class="c-h" fill="{t['muted']}">DMG-3D F1</text>
  <text x="1150" y="30" text-anchor="end" class="c-h" fill="{t['muted']}">DELTA (PP)</text>
  {chr(10).join(row_svg)}
</svg>
"""


def render_sparsity_table(t: dict[str, str]) -> str:
    layers = [
        ("Stem", "64 ch", 100.0, 0.0, False),
        ("ConvBlock 1", "128 ch", 71.6, 28.4, False),
        ("ConvBlock 2", "256 ch", 67.8, 32.2, False),
        ("ConvBlock 3", "512 ch", 43.1, 56.9, False),
        ("Overall Model Average", "All stages", 60.8, 39.2, True),
    ]
    row_svg = []
    for i, (name, ch, act, pru, is_ov) in enumerate(layers):
        y = 48 + i * 40
        fill = t["highlight"] if is_ov else (t["surface"] if i % 2 == 0 else t["alt"])
        bw = 360
        aw = int((act / 100.0) * bw)
        row_svg.append(
            f'<rect x="16" y="{y}" width="1168" height="36" rx="5" fill="{fill}" />'
            f'<text x="32" y="{y+23}" class="c-b" fill="{t["emerald"] if is_ov else t["text"]}">{html.escape(name)}</text>'
            f'<text x="240" y="{y+23}" class="c-m" fill="{t["muted"]}">{ch}</text>'
            f'<rect x="360" y="{y+11}" width="{bw}" height="14" rx="3" fill="{t["bar_bg"]}" />'
            f'<rect x="360" y="{y+11}" width="{aw}" height="14" rx="3" fill="{t["cyan"]}" />'
            f'<text x="860" y="{y+23}" text-anchor="end" class="c-b" fill="{t["cyan"]}">{act:.1f}%</text>'
            f'<text x="1140" y="{y+23}" text-anchor="end" class="c-b" fill="{t["emerald"]}">{pru:.1f}%</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 260" width="1200" height="260" role="img" aria-labelledby="sp-t sp-d">
  <title id="sp-t">Layer-Wise Spatial Sparsity Distribution</title>
  <desc id="sp-d">Active spatial density and pruned spatial percentage across DMG-3D stages.</desc>
  <defs><style>
    .c-h {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 0.8px; }}
    .c-b {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12.5px; font-weight: 700; }}
    .c-m {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12.5px; font-weight: 500; }}
  </style></defs>
  <rect width="1200" height="260" rx="10" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="1199" height="259" rx="9.5" fill="none" stroke="{t['border']}" />
  <text x="32" y="30" class="c-h" fill="{t['muted']}">STAGE</text>
  <text x="240" y="30" class="c-h" fill="{t['muted']}">CHANNELS</text>
  <text x="360" y="30" class="c-h" fill="{t['muted']}">ACTIVE VS PRUNED SPATIAL RATIO</text>
  <text x="860" y="30" text-anchor="end" class="c-h" fill="{t['muted']}">ACTIVE DENSITY</text>
  <text x="1140" y="30" text-anchor="end" class="c-h" fill="{t['muted']}">SPATIAL PRUNED</text>
  {chr(10).join(row_svg)}
</svg>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for theme_name, t in THEMES.items():
        (OUT_DIR / f"benchmark-table-{theme_name}.svg").write_text(render_benchmark_table(t), encoding="utf-8")
        (OUT_DIR / f"per-class-table-{theme_name}.svg").write_text(render_per_class_table(t), encoding="utf-8")
        (OUT_DIR / f"sparsity-table-{theme_name}.svg").write_text(render_sparsity_table(t), encoding="utf-8")
    print("Generated 6 scientific SVG tables.")


if __name__ == "__main__":
    main()
