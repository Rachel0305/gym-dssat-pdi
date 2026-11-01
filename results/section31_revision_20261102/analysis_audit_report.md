# Results 3.1 restructuring audit (2026-11-02)

## Independent data checks

- Re-read the frozen primary-reference means and the 120-policy seed registry; filtered the 40 historical-weather policies. All five sites had eight unique seeds and all were labeled historical 100K.
- Recomputed reference-relative site means directly from the eight seed rows. The resulting yield / irrigation / N changes (%) were: SY -2.75 / -35.0 / -31.1; HL -2.42 / -31.0 / -31.6; LC +1.40 / +36.6 / -34.0; YC -19.81 / -52.5 / -55.1; FQ -2.40 / -48.8 / -44.1.
- Recomputed yield-gain and N3 screens. Gain rule: ten-year mean yield at least 101% of the frozen reference. N3 rule: yield at least 95%; neither water nor N increases; at least one input decreases by at least 10%; small-irrigation fraction <=2/3; irrigation event frequency <=1.5 times the expert schedule. The two classes overlap at 0/40; denominators are 8 seeds/site. Counts reproduce the task's expected matrix exactly.
- References are Expert at SY/HL/YC/FQ and Farmer template at LC. The screen thresholds were post hoc and remain exploratory.

## Management records and representative rule

Four representatives were selected deterministically: among each site's gain-or-N3 candidates, select the yield nearest that candidate-set median; break ties by lower seed. This yielded SY seed 3, HL seed 5, LC seed 1 and FQ seed 2. Ten saved daily CSVs were found for each policy, with seed/checkpoint metadata and annual event sums checked against the core registry. Each action plotted is the logged safe/executed irrigation or nitrogen amount. No simulation or inference was run.

Observed operating summaries are in `representative_management_behavior_summary.csv`; annual details are in `representative_management_annual_summary.csv`. SY seed3 averaged 10.3 irrigation events/year and 61% of irrigation events were <=15 mm; HL seed5 averaged six irrigation and two N events/year; LC seed1 averaged 4.3 irrigation and one N event/year; FQ seed2 had one joint irrigation/N event on DAP1 in every year and one unique yearly action sequence across all ten years. Same-day SWFAC/NSTRES co-occurrence is descriptive and is not interpreted as a causal response mechanism. Positive event rows were not mask-forced no-ops in these four traces.

FQ caveat: the archived FQ seed2 daily log has final grnwt=0 in 2018, which breaks yield closure against the frozen policy summary; irrigation and N event totals still agree. The figure hatches 2018 and uses that log only to show action timing. It is not used for yield or weather-response interpretation. YC had no candidate among eight 100K policies and a matched 100K action-log set was not found in the reviewed archive; the chart labels this as unavailable data, not zero operations. The separate YC seed4 75K exploratory checkpoint is not included in fixed-100K counts or calendars.

## Figures and supplement

- Table1 and Table2 are generated from script formulas and saved as CSV/Markdown.
- Figure1 uses archived daily action rows and documents its representative-selection rule and caveats.
- Figure2 reuses the already reviewed all-40-seed trade-off figure from `section31_primary_reference_20261101`; no new data point was plotted.
- Figure S1 is regenerated from the existing 400 policy-year yield differences, with common y limits.
- Full four-baseline data are included with source filenames in `supplementary_full_baseline_metrics.csv`. FQ 2018 differs between its old four-baseline file and the frozen 126 reference series; the supplement flags this discrepancy and makes no strict cross-source claim. This task does not rerun weather QA or DSSAT.

## Remaining evidence limits

Candidate filters are post hoc. Candidate counts do not estimate prospective training success or field deployment success. Action-day stress indicators do not establish the temporal decision pathway. YC 100K daily action logs were unavailable in the reviewed archive, and FQ 2018 has a yield-closure error in the selected daily log. Existing checkpoint trajectories were not added because this task did not establish a uniform five-site checkpoint cohort. No PPO training, DSSAT simulation, model loading, reward/action changes, or weather regeneration was performed.
