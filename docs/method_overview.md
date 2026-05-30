# Method Overview

The final HuBMAP pipeline is an inference ensemble built on the official
1st-place solution codebase.

## Pipeline

1. Each enabled model generates a prediction PKL with boxes, scores, labels,
   and, when available, masks.
2. Weighted Boxes Fusion combines box predictions from the enabled model PKLs.
3. Because fused boxes do not carry masks, the selected Mask R-CNN model
   regenerates masks for the WBF boxes at high resolution.
4. Only class `0` (`blood_vessel`) is submitted.
5. Binary masks are optionally dilated, encoded with the competition RLE-style
   encoding, and written to Kaggle CSV format.

## Confirmed Best Setting

- WBF members: `r0i`, `r1i`, `s0i`, `s1i`, `sb0i`, `sb1i`, `y0i`, `y1i`,
  `m0i`, `m1i`.
- WBF IoU: `0.70`.
- Score threshold: `0.001`.
- Max predictions per image: `300`.
- Dilation: `0`.
- Mask generator: `m1i`.
- Confirmed score: Private `0.591`, Public `0.312`.

## Notes

Dilation was tested and should remain disabled for the current best setup.
The repository keeps no-dilation as the default safe candidate.
