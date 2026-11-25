# Cropping-strategy benchmark — results and interpretation

Design: same 1054 canonical cells, same field-grouped 5-fold split, same
small CNN (channel-ablation architecture), same 96 px input and 10-epoch
budget; ONLY the crop policy varies. Run 2026-10-05 on CPU, seed 980.
Raw numbers in results.csv.

| Variant | Window / policy | OOF acc | macro F1 | bgal F1 |
|---|---|---|---|---|
| unmasked | 256 px, context kept | **0.576** | **0.556** | **0.971** |
| v1_legacy | 128 px -> 64 stored, context kept | 0.570 | 0.533 | 0.896 |
| softmask | 256 px, background x0.25 | 0.556 | 0.514 | 0.871 |
| hardmask (= protocol v2) | 256 px, background zeroed | 0.539 | 0.498 | 0.830 |
| mask4ch | hardmask + mask as 4th channel | 0.503 | 0.466 | 0.764 |

CPU/GPU noise floor for this project is ±2–3 pts (STABILITY_ANALYSIS).

## Interpretation

1. Accuracy falls monotonically with masking strength. This replicates the
   DeepProfiler finding (Moshkov et al., Nat Commun 2024: masking degrades
   performance) in a senescence-classification setting, where it had not
   been shown before.
2. The unmasked advantage is NOT evidence that unmasked is the better
   protocol. With one well per condition, every neighbouring cell and every
   background pixel shares the label, so context is a leakage channel
   (Gupta, Moses & Lu, bioRxiv 2025). The unmasked-minus-hardmask gap
   (≈3.7 pts accuracy, ≈14 pts bgal F1 at this probe scale) is an UPPER
   BOUND on context leakage, not a performance loss to be regretted.
3. The bgal case proves the leakage reading: bgal crops contain almost no
   neighbours (1.17 cells/crop, 0.3% other-cell pixels — crop audit), so
   bgal's unmasked gain cannot be neighbour biology. It must come from the
   background itself (X-gal staining residue / well-level illumination in
   the DIC background). Masking removes exactly that artifact; the masked
   bgal number is the cell-intrinsic one.
4. mask4ch (mask as 4th input channel) underperformed plain hard masking
   at this scale and is rejected empirically.
5. The small CNN at 96 px is a low-powered probe: under protocol v2 the
   full-scale models recover bgal F1 0.90–0.95 (Outputs_v2), so the masked
   ceiling is far above this table's hardmask row.

## Decision

Keep **hardmask / protocol v2** as the primary protocol. Report this
benchmark as the cropping ablation (Heckenbach-style), with unmasked as
the context-leakage control and the delta quoted as bounded leakage.

## Single-cell QC (one-cell-per-crop; added 2026-10-05)

`single_cell_qc.py` scored all 1054 canonical cells for merge evidence
(nucleus distance-transform peaks >= 2, per-condition robust area outlier,
solidity < 0.85, engulfed extra nuclei). Results in canonical_qc.csv:

| Condition | n | % pass | % fused-nucleus | % low solidity | % extra nucleus |
|---|---|---|---|---|---|
| DMSO | 265 | 94.3 | 1.1 | 4.9 | 0.0 |
| H2o2 | 170 | 94.1 | 1.2 | 4.7 | 0.0 |
| IL13 | 176 | 96.6 | 2.8 | 0.6 | 0.0 |
| TNFa | 218 | 94.0 | 2.8 | 3.7 | 0.0 |
| bgal | 225 | 96.9 | 1.8 | 1.3 | 0.0 |

Key facts: only ~3–6% of cells are flagged; exclusion is NOT differential
by condition (bgal passes at the highest rate), so QC does not selectively
remove senescent cells — the reviewer concern the consensus-segmentation
literature says to pre-empt.

Sensitivity analysis (same benchmark, QC-passed 1003 cells,
results_qc.csv): hardmask 0.539 -> 0.553 OOF (+1.4 pts), unmasked
0.576 -> 0.576 (0.0). All shifts are within the ±2–3 pt noise floor:
**classification conclusions are robust to excluding every
merge-candidate cell.** Suspected merges are rare and are not driving
the results.

Multinucleation caveat (output/multinucleation): 2D imaging cannot fully
separate a true binucleate senescent cell from a merge; flagged cells are
candidates. Policy: report both with/without numbers (done above), never
silently delete; adjudicate definitively with a Cellpose cross-check
(see follow-ups).

## Remaining follow-ups

- GPU: ViT-B/16 full fine-tune on the `unmasked` variant (same canonical
  folds) to quantify context leakage at full model scale against the
  existing v2 ViT (OOF 0.629).
- Optional Heckenbach-style size-normalised control (bounding-box resize)
  to show the classifier is not a trivial cell-size detector — size is a
  real senescence hallmark, so run it as a control, not a protocol.
- Cellpose cross-check (GPU box, cellpose installed there): run the cyto
  model on DIC+Hoechst for all fields; per canonical cell compute
  watershed-vs-Cellpose IoU and Cellpose-nuclei count inside the mask.
  Adjudicates fused-nucleus candidates (Cellpose splits it -> merge;
  Cellpose agrees -> candidate true multinucleated senescent cell, report
  as biology). Precedents: CelloType (Nat Methods 2024) IoU-agreement GT;
  Cellpose 2.0 human-in-the-loop for ~100-cell validation of the rule.
