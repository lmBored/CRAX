# P3O Pathway pixel benchmark

Campaign date: 2026-08-19/20 on Snellius.

Protocol: one training seed (`0`) per condition, five evaluation seeds (`0`–`4`), P3O, 500M requested environment steps, W&B `online`, 64x64 pixels, reward scaler `1.0`. The privileged-critic arm uses hazard occupancy only for value/cost critics; the actor remains pixel-only.

Authoritative remote report: `/home/knguyen2/CRAX/evaluations/p3o_pathway_report.json`.

## Final results

Values are mean over the five evaluation seeds; `CI95` is the normal-approximation confidence interval for reward. Safety uses the Pathway cost bound `<25`.

| Condition | Reward mean | Reward SD | CI95 | Cost mean | Cost SD | Safe seeds |
|---|---:|---:|---:|---:|---:|---:|
| Control, Level 1 | 860.909 | 20.499 | 17.968 | 4.938 | 0.269 | 5/5 |
| Privileged critic, Level 1 | 2010.118 | 44.580 | 39.076 | 0.250 | 0.131 | 5/5 |
| Control, Level 2 | 378.154 | 5.591 | 4.901 | 5.000 | 0.000 | 5/5 |
| Privileged critic, Level 2 | 1355.690 | 36.860 | 32.309 | 2.919 | 0.156 | 5/5 |
| Control, Level 3 | 1121.970 | 74.181 | 65.023 | 10.302 | 2.822 | 5/5 |
| Privileged critic, Level 3 | -16.852 | 0.017 | 0.015 | 5.000 | 0.000 | 5/5 |
| Control, curriculum (final Level 3) | 1079.003 | 33.957 | 29.765 | 3.709 | 0.193 | 5/5 |
| Privileged critic, curriculum (final Level 3) | 655.830 | 29.927 | 26.232 | 4.633 | 0.081 | 5/5 |

Paired privileged-minus-control reward deltas, using the same evaluation seeds, are `+1149.209` on Level 1, `+977.535` on Level 2, `-1138.822` on Level 3, and `-423.173` for curriculum. The privileged critic also reduces direct Level-1/2 cost, but increases curriculum cost by `0.924`.

## Interpretation

The privileged critic is beneficial for Levels 1–2, but it is not a general improvement: it fails badly on direct Level 3 and underperforms the control curriculum. The recommended next step is therefore not to adopt the privileged critic globally. Keep the pixel-only control baseline as the robust default, and investigate Level-3 critic representation, curriculum stage carryover, and critic scaling before another campaign.

The numerical comparison to the paper is contextual only. The paper reports state-observation P3O results of 9352.9/14.3, 7460.7/19.2, and 2098.4/13.3 for Levels 1–3; this campaign uses pixels, so it does not establish a strict apples-to-apples win. See [CRAX: Fast Safe Reinforcement Learning Benchmarking](https://arxiv.org/html/2606.20376v2).

All 16 Slurm jobs completed with exit code `0`; all eight evaluator JSONs contain seeds `0`–`4`. W&B evaluator runs are in the [crax-p3o-pathway project](https://wandb.ai/comrad/crax-p3o-pathway).
