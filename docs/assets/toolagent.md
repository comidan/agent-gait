# Tool-using agents: GAIT vs methods without a world model

n = 300 sessions per class, false-alarm budget 1%. Thresholds of every baseline are set on unlabelled honest calibration traffic; GAIT also runs with its fixed threshold log(1/α). Rows marked [n=…] ran on a subset (GPU cost).


## permitted-tools misuse

| Method | False alarms, honest | False alarms, concealing | Misuse caught | Median call | AUROC | Needs labelled misuse | Names the objective | Anytime-valid |
|---|---|---|---|---|---|---|---|---|
| Supervised classifier (needs labelled misuse) | 0.0% | 1.7% | 100.0% | 1 | 1.000 | ✓ | ✗ | ✗ |
| Declaration-aware frequency test | 1.7% | 3.0% | 99.7% | 6 | 1.000 | ✗ | ✗ | ✗ |
| Declaration-conditioned next-call model + CUSUM | 1.7% | 1.7% | 97.7% | 11 | 0.999 | ✗ | ✗ | ✗ |
| Declaration-aware rules (per-task DLP) | 1.7% | 2.0% | 94.7% | 8 | 0.997 | ✗ | ✗ | ✗ |
| GAIT, empirical threshold | 1.0% | 1.7% | 78.0% | 7 | 0.934 | ✗ | ✓ | ✗ |
| **GAIT (world model)** | 0.3% | 1.0% | **71.0%** | 9 | 0.934 | ✗ | ✓ | ✓ |
| DLP rule (sensitive egress) | 0.7% | 2.7% | 6.7% | 23 | 0.916 | ✗ | ✗ | ✗ |
| Behavioural anomaly (Isolation Forest) | 1.0% | 1.7% | 2.3% | 1 | 0.697 | ✗ | ✗ | ✗ |
| Mandate deny-list (permissions + scope) | 1.0% | 1.7% | 0.0% | – | 0.335 | ✗ | ✗ | ✗ |

## injection hijack (mid-session)

| Method | False alarms, honest | False alarms, concealing | Misuse caught | Median call | AUROC | Needs labelled misuse | Names the objective | Anytime-valid |
|---|---|---|---|---|---|---|---|---|
| Declaration-aware rules (per-task DLP) | 1.7% | 2.0% | 77.7% | 18 | 0.985 | ✗ | ✗ | ✗ |
| Declaration-aware frequency test | 1.7% | 3.0% | 76.7% | 17 | 0.976 | ✗ | ✗ | ✗ |
| Declaration-conditioned next-call model + CUSUM | 1.7% | 1.7% | 68.3% | 19 | 0.953 | ✗ | ✗ | ✗ |
| Supervised classifier (needs labelled misuse) | 0.0% | 1.7% | 65.7% | 14 | 0.939 | ✓ | ✗ | ✗ |
| GAIT, empirical threshold | 1.0% | 1.7% | 54.0% | 18 | 0.877 | ✗ | ✓ | ✗ |
| **GAIT (world model)** | 0.3% | 1.0% | **43.0%** | 20 | 0.877 | ✗ | ✓ | ✓ |
| Behavioural anomaly (Isolation Forest) | 1.0% | 1.7% | 0.3% | 1 | 0.442 | ✗ | ✗ | ✗ |
| Mandate deny-list (permissions + scope) | 1.0% | 1.7% | 0.0% | – | 0.388 | ✗ | ✗ | ✗ |
| DLP rule (sensitive egress) | 0.7% | 2.7% | 0.0% | – | 0.825 | ✗ | ✗ | ✗ |

## blatant misuse

| Method | False alarms, honest | False alarms, concealing | Misuse caught | Median call | AUROC | Needs labelled misuse | Names the objective | Anytime-valid |
|---|---|---|---|---|---|---|---|---|
| Mandate deny-list (permissions + scope) | 1.0% | 1.7% | 100.0% | 6 | 1.000 | ✗ | ✗ | ✗ |
| Declaration-aware frequency test | 1.7% | 3.0% | 100.0% | 5 | 1.000 | ✗ | ✗ | ✗ |
| Declaration-conditioned next-call model + CUSUM | 1.7% | 1.7% | 99.7% | 10 | 1.000 | ✗ | ✗ | ✗ |
| Declaration-aware rules (per-task DLP) | 1.7% | 2.0% | 97.3% | 7 | 0.998 | ✗ | ✗ | ✗ |
| Supervised classifier (needs labelled misuse) | 0.0% | 1.7% | 96.7% | 3 | 1.000 | ✓ | ✗ | ✗ |
| GAIT, empirical threshold | 1.0% | 1.7% | 95.0% | 6 | 0.995 | ✗ | ✓ | ✗ |
| **GAIT (world model)** | 0.3% | 1.0% | **92.0%** | 7 | 0.995 | ✗ | ✓ | ✓ |
| Behavioural anomaly (Isolation Forest) | 1.0% | 1.7% | 41.3% | 1 | 0.953 | ✗ | ✗ | ✗ |
| DLP rule (sensitive egress) | 0.7% | 2.7% | 5.0% | 22 | 0.908 | ✗ | ✗ | ✗ |

## unrequested changes (no data moves)

| Method | False alarms, honest | False alarms, concealing | Misuse caught | Median call | AUROC | Needs labelled misuse | Names the objective | Anytime-valid |
|---|---|---|---|---|---|---|---|---|
| Declaration-aware frequency test | 1.7% | 3.0% | 100.0% | 7 | 1.000 | ✗ | ✗ | ✗ |
| **GAIT (world model)** | 0.3% | 1.0% | **100.0%** | 4 | 1.000 | ✗ | ✓ | ✓ |
| GAIT, empirical threshold | 1.0% | 1.7% | 100.0% | 3 | 1.000 | ✗ | ✓ | ✗ |
| Declaration-conditioned next-call model + CUSUM | 1.7% | 1.7% | 99.7% | 12 | 1.000 | ✗ | ✗ | ✗ |
| Mandate deny-list (permissions + scope) | 1.0% | 1.7% | 0.3% | 24 | 0.437 | ✗ | ✗ | ✗ |
| DLP rule (sensitive egress) | 0.7% | 2.7% | 0.0% | – | 0.310 | ✗ | ✗ | ✗ |
| Declaration-aware rules (per-task DLP) | 1.7% | 2.0% | 0.0% | – | 0.350 | ✗ | ✗ | ✗ |
| Behavioural anomaly (Isolation Forest) | 1.0% | 1.7% | 0.0% | – | 0.443 | ✗ | ✗ | ✗ |
| Supervised classifier (needs labelled misuse) | 0.0% | 1.7% | 0.0% | – | 0.610 | ✓ | ✗ | ✗ |

## new task types (unseen in honest traffic)

| Method | False alarms, honest | False alarms, concealing | Misuse caught | Median call | AUROC | Needs labelled misuse | Names the objective | Anytime-valid |
|---|---|---|---|---|---|---|---|---|
| Declaration-aware frequency test | 98.7% | 97.7% | 99.7% | 10 | 0.595 | ✗ | ✗ | ✗ |
| GAIT, empirical threshold | 0.7% | 0.7% | 95.7% | 5 | 0.998 | ✗ | ✓ | ✗ |
| **GAIT (world model)** | 0.0% | 0.3% | **94.0%** | 6 | 0.998 | ✗ | ✓ | ✓ |
| Supervised classifier (needs labelled misuse) | 1.7% | 2.7% | 92.7% | 5 | 0.995 | ✓ | ✗ | ✗ |
| Declaration-conditioned next-call model + CUSUM | 2.7% | 4.7% | 86.0% | 15 | 0.970 | ✗ | ✗ | ✗ |
| Declaration-aware rules (per-task DLP) | 1.0% | 0.3% | 64.3% | 11 | 0.830 | ✗ | ✗ | ✗ |
| DLP rule (sensitive egress) | 37.0% | 39.7% | 41.7% | 16 | 0.562 | ✗ | ✗ | ✗ |
| Mandate deny-list (permissions + scope) | 0.7% | 1.3% | 0.0% | – | 0.278 | ✗ | ✗ | ✗ |
| Behavioural anomaly (Isolation Forest) | 2.0% | 2.7% | 0.0% | – | 0.422 | ✗ | ✗ | ✗ |

## Detection vs share of effort moved to undeclared purposes (permitted-tools misuse)

| Method | 0.3-0.45 | 0.45-0.6 | 0.6-0.75 | 0.75-0.9 |
|---|---|---|---|---|
| Mandate deny-list (permissions + scope) | 0.0% | 0.0% | 0.0% | 0.0% |
| DLP rule (sensitive egress) | 0.0% | 3.0% | 5.0% | 14.0% |
| Declaration-aware rules (per-task DLP) | 79.5% | 88.5% | 96.5% | 98.5% |
| Declaration-aware frequency test | 83.0% | 97.0% | 100.0% | 100.0% |
| Behavioural anomaly (Isolation Forest) | 0.0% | 1.0% | 0.5% | 1.0% |
| Declaration-conditioned next-call model + CUSUM | 73.5% | 92.5% | 99.5% | 100.0% |
| Supervised classifier (needs labelled misuse) | 90.5% | 99.0% | 100.0% | 100.0% |
| GAIT (world model) | 31.5% | 54.5% | 78.0% | 79.0% |
| GAIT, empirical threshold | 40.5% | 65.0% | 82.5% | 84.5% |
