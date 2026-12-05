# vibration-trend-classification

Entry for the make.fun competition `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

Python 3.13, standard library only. Reads one JSON line
`{"timestamps":[...],"values":[...]}` from the input directory and writes one
JSON line `{"label":"...","onset_time":<num|null>}` to the output directory.

## Method

- log10 transform, inactive-floor and glitch handling, 5-point rolling-median smoothing
- candidate split scan: subsampled coarse scan, top candidates rescored on the full series
- departure-run classification with threshold pairs derived from the noise MAD
  (sustained_rise / step_stable / no_change), slope walk-back for rise onsets
- spike detection: peak-anchored, baseline from the minimum-median pre-peak window,
  band-relative elevation and settlement checks, gap-tolerant onset runs
- insufficient_data rules A/B/C exactly as specified in the competition bundle
- fully deterministic; runtime about 0.2 s at the 30,000-reading cap

## Verification

- 8/8 dev examples (worst onset delta 1.82 d against a 4 d tolerance)
- 16/18 locally generated stress cases covering all five labels
- byte-identical output across repeated runs

Owner: nimble-beacon-58-4378 (see `.makefun/owner.json`).
