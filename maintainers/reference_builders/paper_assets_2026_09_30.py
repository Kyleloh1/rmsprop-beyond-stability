"""Paper assets replaced on 2026-09-30 by maintainers/history/paper_figures_2026_09_30.py.

Until 2026-09-30 the paper assets in reference/paper_figures were the unedited
legacy figures, so several reference_values.json files record the legacy
figure hash with the note that it equals the paper asset. On 2026-09-30 the
manuscript sync replaced 20 assets by the outputs of the paper-2026-09-30
driver. The builders keep the legacy hash as provenance and add
``paper_asset_entry(asset)``, the hash of the current asset with the date and
the reason of the replacement.

Inputs
------
reference/paper_figures/<asset> (read for its SHA-256).

Outputs
-------
paper_asset_entry(asset) -> dict(asset, sha256, replaced, reason, producer).
"""

import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATE = "2026-09-30"
PRODUCER = "maintainers/history/paper_figures_2026_09_30.py (outputs/<workflow>/paper-2026-09-30)"
RECOLOURED = "orbit clouds drawn in one colour instead of alternating parity colours; plotted data unchanged"

REASONS = {
    "high-h/normalized_radius_scaling.pdf": "slope-one and slope-two reference lines drawn, as the caption states (D14)",
    "Bif-Analysis-Images/primary_circle_birth.pdf": "circles solved under A_sym (the legacy figure evaluated A_old "
                                                    "records under A_sym)",
    "Multistability/attracting_saddle_tori.pdf": "tori Newton-Krylov corrected under A_sym (legacy: A_old fields "
                                                 "checked under A_sym)",
    "Multistability/saddle_torus_c0.pdf": "saddle torus Newton-Krylov corrected under A_sym (legacy: A_old field "
                                          "checked under A_sym)",
    "Multistability/six_sets_projections.pdf": "tori corrected under A_sym and both torus components drawn, as the "
                                               "caption states (D3)",
    "Parameter-Survey/rmsprop_h_beta_atlas.pdf": RECOLOURED,
    "Bif-Analysis-Images/strange_attractor_gallery.pdf": RECOLOURED,
}


def paper_asset_entry(asset):
    """Record of a paper asset replaced on 2026-09-30 (asset path relative to reference/paper_figures)."""
    path = REPO / "reference" / "paper_figures" / asset
    return dict(asset=f"reference/paper_figures/{asset}",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                replaced=DATE, reason=REASONS[asset], producer=PRODUCER)
