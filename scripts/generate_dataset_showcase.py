"""
DMG-3D Curated 15 Wildlife Species Dataset Showcase Generator (Python Stdlib Only).

Generates assets/readme/dataset/dataset-showcase-{dark,light}.svg (1200x640).
"""

from __future__ import annotations

import html
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "readme" / "dataset"

THEMES = {
    "dark": {
        "bg": "#0B1120",
        "surface": "#111827",
        "alt": "#162032",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "cyan": "#06B6D4",
        "emerald": "#10B981",
        "violet": "#8B5CF6",
        "border": "rgba(248,250,252,0.12)",
    },
    "light": {
        "bg": "#FFFFFF",
        "surface": "#F8FAFC",
        "alt": "#F1F5F9",
        "text": "#0F172A",
        "muted": "#475569",
        "cyan": "#0284C7",
        "emerald": "#059669",
        "violet": "#7C3AED",
        "border": "rgba(15,23,42,0.12)",
    },
}

SPECIES = [
    ("01", "Alouatta_caraya", "Black Howler Monkey"),
    ("02", "Alouatta_seniculus", "Red Howler Monkey"),
    ("03", "Aramides_cajaneus", "Grey-cowled Wood Rail"),
    ("04", "Bos_taurus", "Cattle"),
    ("05", "Crax_blumenbachii", "Red-billed Curassow"),
    ("06", "Crypturellus_soui", "Little Tinamou"),
    ("07", "Cuniculus_paca", "Lowland Paca"),
    ("08", "Gorilla_gorilla", "Western Gorilla"),
    ("09", "Odontophorus_gujanensis", "Marbled Wood Quail"),
    ("10", "Ortalis_cinereiceps", "Grey-headed Chachalaca"),
    ("11", "Penelope_jacquacu", "Spix's Guan"),
    ("12", "Potos_flavus", "Kinkajou"),
    ("13", "Tapirus_bairdii", "Baird's Tapir"),
    ("14", "Tayassu_pecari", "White-lipped Peccary"),
    ("15", "Vulpes_vulpes", "Red Fox"),
]


def render_showcase(t: dict[str, str]) -> str:
    cards = [
        ("WILDLIFE SPECIES", "15", "SA-FARI curated", t["emerald"]),
        ("SOURCE VIDEOS", "648", "468 / 90 / 90 split", t["cyan"]),
        ("EXTRACTED CLIPS", "28,655", "16-frame clips", t["emerald"]),
        ("SPATIAL RESOLUTION", "112 × 112", "Stride 8 · 8 workers", t["cyan"]),
    ]
    card_svg = []
    for i, (lbl, val, sub, acc) in enumerate(cards):
        x = 24 + i * 292
        card_svg.append(
            f'<g transform="translate({x}, 20)">'
            f'<rect width="276" height="80" rx="8" fill="{t["surface"]}" stroke="{t["border"]}" />'
            f'<rect x="0" y="14" width="3.5" height="52" rx="1.75" fill="{acc}" />'
            f'<text x="16" y="24" class="d-lbl" fill="{t["muted"]}">{html.escape(lbl)}</text>'
            f'<text x="16" y="50" class="d-val" fill="{t["text"]}">{html.escape(val)}</text>'
            f'<text x="16" y="68" class="d-sub" fill="{acc}">{html.escape(sub)}</text>'
            f'</g>'
        )

    sp_svg = []
    for i, (num, sci, com) in enumerate(SPECIES):
        col = 0 if i < 8 else 1
        row = i if i < 8 else i - 8
        x = 24 + col * 580
        y = 144 + row * 32
        fill = t["surface"] if row % 2 == 0 else t["alt"]
        sp_svg.append(
            f'<rect x="{x}" y="{y}" width="572" height="28" rx="4" fill="{fill}" />'
            f'<text x="{x+12}" y="{y+18}" class="d-num" fill="{t["cyan"]}">{num}</text>'
            f'<text x="{x+40}" y="{y+18}" class="d-sci" fill="{t["text"]}">{html.escape(sci)}</text>'
            f'<text x="{x+558}" y="{y+18}" text-anchor="end" class="d-com" fill="{t["muted"]}">{html.escape(com)}</text>'
        )

    # Split bars (width 1152)
    bw = 1152
    v_tr, v_va, v_te = int(468 / 648 * bw), int(90 / 648 * bw), bw - int(468 / 648 * bw) - int(90 / 648 * bw)
    c_tr, c_va, c_te = int(20769 / 28655 * bw), int(4077 / 28655 * bw), bw - int(20769 / 28655 * bw) - int(4077 / 28655 * bw)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 600" width="1200" height="600" role="img" aria-labelledby="ds-t ds-d">
  <title id="ds-t">Curated 15 Wildlife Species Benchmark</title>
  <desc id="ds-d">SA-FARI 15-species dataset overview, species directory, train/val/test split bars, and preprocessing strip.</desc>
  <defs><style>
    .d-lbl {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 1px; }}
    .d-val {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 22px; font-weight: 700; }}
    .d-sub {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 11.5px; font-weight: 500; }}
    .d-num {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; font-weight: 700; }}
    .d-sci {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12px; font-weight: 600; }}
    .d-com {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12px; }}
  </style></defs>
  <rect width="1200" height="600" rx="10" fill="{t['bg']}" />
  <rect x="0.5" y="0.5" width="1199" height="599" rx="9.5" fill="none" stroke="{t['border']}" />

  {chr(10).join(card_svg)}

  <text x="24" y="130" class="d-lbl" fill="{t['muted']}">SPECIES DIRECTORY (15 CLASSES — ORDERED BY CLASSES.TXT)</text>
  {chr(10).join(sp_svg)}

  <!-- Split Bars -->
  <text x="24" y="424" class="d-lbl" fill="{t['muted']}">SOURCE VIDEO DISTRIBUTION (648 VIDEOS) — TRAIN 468 (72.2%) · VAL 90 (13.9%) · TEST 90 (13.9%)</text>
  <rect x="24" y="434" width="{v_tr}" height="14" rx="3" fill="{t['emerald']}" />
  <rect x="{24+v_tr+2}" y="434" width="{v_va-2}" height="14" rx="3" fill="{t['cyan']}" />
  <rect x="{24+v_tr+v_va+2}" y="434" width="{v_te-2}" height="14" rx="3" fill="{t['violet']}" />

  <text x="24" y="476" class="d-lbl" fill="{t['muted']}">EXTRACTED CLIP DISTRIBUTION (28,655 CLIPS) — TRAIN 20,769 (72.5%) · VAL 4,077 (14.2%) · TEST 3,809 (13.3%)</text>
  <rect x="24" y="486" width="{c_tr}" height="14" rx="3" fill="{t['emerald']}" />
  <rect x="{24+c_tr+2}" y="486" width="{c_va-2}" height="14" rx="3" fill="{t['cyan']}" />
  <rect x="{24+c_tr+c_va+2}" y="486" width="{c_te-2}" height="14" rx="3" fill="{t['violet']}" />

  <!-- Preprocessing Strip -->
  <rect x="24" y="526" width="1152" height="52" rx="8" fill="{t['surface']}" stroke="{t['border']}" />
  <text x="44" y="556" class="d-lbl" fill="{t['cyan']}">PREPROCESSING:</text>
  <text x="170" y="556" class="d-com" fill="{t['text']}">112 × 112 Resolution  ·  Temporal Stride: 8 Frames  ·  Parallel Workers: 8  ·  Cache: data/processed/</text>
</svg>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for theme_name, t in THEMES.items():
        (OUT_DIR / f"dataset-showcase-{theme_name}.svg").write_text(render_showcase(t), encoding="utf-8")
    print("Generated 2 dataset showcase SVGs.")


if __name__ == "__main__":
    main()
