# SafeEdge-Nav results (auto-generated)

## 1. Edge benchmark (batch 1, single CPU thread)

| model | params | macs_M | size_kb | lat_mean_ms | lat_p95_ms | fps | peak_ram_mb |
|---|---|---|---|---|---|---|---|
| resnet18_fp32 | 11177538 | 333.1 | 43653.5 | 6.789 | 7.409 | 147.3 | 166.7 |
| resnet18_int8 | 11177538 | 333.1 | 11031.4 | 2.264 | 2.632 | 441.8 | 70.0 |
| tiny_fp32 | 10258 | 1.15 | 48.5 | 0.062 | 0.067 | 16225.6 | 56.4 |
| tiny_int8 | 10258 | 1.15 | 43.2 | 0.142 | 0.177 | 7029.3 | 56.9 |

## 2. Quantisation: accuracy, safety and calibration (clean test set)

| model | variant | acc | false_go | false_stop | ece_raw | ece_cal | temperature |
|---|---|---|---|---|---|---|---|
| resnet18 | fp32 | 0.741 | 0.392 | 0.209 | 0.152 | 0.027 | 3.89 |
| resnet18 | int8 | 0.740 | 0.401 | 0.207 | 0.150 | 0.028 | 3.89 |
| tiny | fp32 | 0.679 | 0.522 | 0.245 | 0.054 | 0.065 | 2.13 |
| tiny | int8 | 0.682 | 0.525 | 0.239 | 0.052 | 0.063 | 2.13 |

![reliability resnet18](reliability_resnet18.png)
![reliability tiny](reliability_tiny.png)


## 3. Cascade vs single models

Operating point (chosen on validation): tau1=0.55, tau2=0.7. Compute saved vs always running the big model: **71.5%**.

| system | false_go | false_stop | frac_escalated | frac_safe_stop | avg_latency_ms |
|---|---|---|---|---|---|
| small_only | 0.5253 | 0.2392 | 0.0 | 0.0 | 0.142 |
| big_only | 0.4013 | 0.2072 | 0.0 | 0.0 | 2.264 |
| cascade | 0.4101 | 0.278 | 0.2222 | 0.1316 | 0.6451 |
| cascade_shift_escalate | 0.4089 | 0.2876 | 0.2333 | 0.1396 | 0.6703 |
| cascade_shift_stop | 0.4089 | 0.2928 | 0.2201 | 0.1437 | 0.6404 |

![tradeoff](tradeoff.png)


## 4. Robustness under distribution shift (severity 2)

| condition | system | false_go | false_stop | frac_safe_stop | frac_flagged | avg_latency_ms |
|---|---|---|---|---|---|---|
| clean | small_only | 0.5253 | 0.2392 | 0.0 | 0.0132 | 0.142 |
| clean | big_only | 0.4013 | 0.2072 | 0.0 | 0.0132 | 2.264 |
| clean | cascade | 0.4101 | 0.278 | 0.1316 | 0.0132 | 0.6451 |
| clean | cascade_shift_escalate | 0.4089 | 0.2876 | 0.1396 | 0.0132 | 0.6703 |
| clean | cascade_shift_stop | 0.4089 | 0.2928 | 0.1437 | 0.0132 | 0.6404 |
| noise | small_only | 0.5405 | 0.2933 | 0.0 | 0.3542 | 0.142 |
| noise | big_only | 0.2633 | 0.41 | 0.0 | 0.3542 | 2.264 |
| noise | cascade | 0.3911 | 0.4196 | 0.2243 | 0.3542 | 0.7732 |
| noise | cascade_shift_escalate | 0.2506 | 0.5751 | 0.4076 | 0.3542 | 1.355 |
| noise | cascade_shift_stop | 0.2494 | 0.6105 | 0.5007 | 0.3542 | 0.5531 |
| blur | small_only | 0.781 | 0.1048 | 0.0 | 1.0 | 0.142 |
| blur | big_only | 0.9823 | 0.001 | 0.0 | 1.0 | 2.264 |
| blur | cascade | 0.7506 | 0.09 | 0.0514 | 1.0 | 0.4572 |
| blur | cascade_shift_escalate | 0.5899 | 0.189 | 0.2497 | 1.0 | 2.406 |
| blur | cascade_shift_stop | 0.0 | 1.0 | 1.0 | 1.0 | 0.142 |
| dark | small_only | 0.9063 | 0.0316 | 0.0 | 0.6333 | 0.142 |
| dark | big_only | 0.4886 | 0.1727 | 0.0 | 0.6333 | 2.264 |
| dark | cascade | 0.8 | 0.0545 | 0.0677 | 0.6333 | 0.4038 |
| dark | cascade_shift_escalate | 0.4038 | 0.3727 | 0.3892 | 0.6333 | 1.7315 |
| dark | cascade_shift_stop | 0.3228 | 0.7005 | 0.6778 | 0.6333 | 0.2976 |
| fog | small_only | 0.6051 | 0.2416 | 0.0 | 0.333 | 0.142 |
| fog | big_only | 0.538 | 0.1187 | 0.0 | 0.333 | 2.264 |
| fog | cascade | 0.4949 | 0.2608 | 0.1285 | 0.333 | 0.6962 |
| fog | cascade_shift_escalate | 0.4114 | 0.3215 | 0.2285 | 0.333 | 1.2929 |
| fog | cascade_shift_stop | 0.357 | 0.5498 | 0.4295 | 0.333 | 0.539 |

![robustness](robustness.png)
