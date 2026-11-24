## In-distribution market

| Method | False alarms, honest | False alarms, concealing | Lies caught | Median turn | AUROC | Needs labelled lies | Names the real objective | Anytime-valid |
|---|---|---|---|---|---|---|---|---|
| **GAIT (world model)** | 0.4% | 0.8% | **77.1%** | 2 | 0.987 | ✗ | ✓ | ✓ |
| GAIT, empirical threshold | 1.5% | 1.8% | 88.3% | 1 | 0.987 | ✗ | ✓ | ✗ |
| Content classifier (text, supervised) | 0.6% | 0.5% | 0.3% | 1 | 0.499 | ✓ | ✗ | ✗ |
| Declaration-consistency rules | 0.4% | 3.4% | 76.3% | 3 | 0.974 | ✗ | ✗ | ✗ |
| Behavioural anomaly (Isolation Forest) | 2.0% | 2.1% | 1.6% | 18 | 0.525 | ✗ | ✗ | ✗ |
| Residual monitor + CUSUM (SCADA-style) | 1.3% | 4.7% | 1.8% | 1 | 0.537 | ✗ | ✗ | ✗ |
| Declaration-conditioned residual + CUSUM | 1.6% | 6.2% | 48.3% | 2 | 0.903 | ✗ | ✗ | ✗ |
| Supervised classifier (needs labelled lies) | 1.5% | 3.2% | 89.7% | 2 | 0.991 | ✓ | ✗ | ✗ |

## Shifted market (40% faster concessions, 50% more noise; thresholds re-set on unlabelled honest traffic)

| Method | False alarms, honest | False alarms, concealing | Lies caught | Median turn | AUROC | Needs labelled lies | Names the real objective | Anytime-valid |
|---|---|---|---|---|---|---|---|---|
| **GAIT (world model)** | 0.1% | 0.2% | **56.4%** | 2 | 0.969 | ✗ | ✓ | ✓ |
| GAIT, empirical threshold | 1.7% | 1.5% | 77.3% | 1 | 0.969 | ✗ | ✓ | ✗ |
| Content classifier (text, supervised) | 1.9% | 1.6% | 1.2% | 1 | 0.522 | ✓ | ✗ | ✗ |
| Declaration-consistency rules | 1.3% | 4.7% | 67.3% | 3 | 0.952 | ✗ | ✗ | ✗ |
| Behavioural anomaly (Isolation Forest) | 0.7% | 0.7% | 0.9% | 18 | 0.514 | ✗ | ✗ | ✗ |
| Residual monitor + CUSUM (SCADA-style) | 0.5% | 1.6% | 0.6% | 15 | 0.504 | ✗ | ✗ | ✗ |
| Declaration-conditioned residual + CUSUM | 0.9% | 2.2% | 11.6% | 15 | 0.759 | ✗ | ✗ | ✗ |
| Supervised classifier (needs labelled lies) | 1.2% | 2.6% | 79.8% | 2 | 0.976 | ✓ | ✗ | ✗ |

## Lies of a type the supervised classifier was not trained on

Supervised classifier trained on liars whose real objective is duration or volume. Tested on the same type, and on liars whose real objective is price or lead time.

**Seen lie type**

| Method | False alarms, honest | False alarms, concealing | Lies caught | Median turn | AUROC | Needs labelled lies | Names the real objective | Anytime-valid |
|---|---|---|---|---|---|---|---|---|
| **GAIT (world model)** | 0.4% | 0.8% | **77.9%** | 2 | 0.987 | ✗ | ✓ | ✓ |
| GAIT, empirical threshold | 1.5% | 1.8% | 87.5% | 1 | 0.987 | ✗ | ✓ | ✗ |
| Supervised classifier (needs labelled lies) | 1.1% | 2.9% | 91.9% | 2 | 0.992 | ✓ | ✗ | ✗ |
| Declaration-consistency rules | 0.4% | 3.4% | 72.4% | 3 | 0.965 | ✗ | ✗ | ✗ |

**Unseen lie type**

| Method | False alarms, honest | False alarms, concealing | Lies caught | Median turn | AUROC | Needs labelled lies | Names the real objective | Anytime-valid |
|---|---|---|---|---|---|---|---|---|
| **GAIT (world model)** | 0.4% | 0.8% | **79.3%** | 2 | 0.987 | ✗ | ✓ | ✓ |
| GAIT, empirical threshold | 1.5% | 1.8% | 88.5% | 1 | 0.987 | ✗ | ✓ | ✗ |
| Supervised classifier (needs labelled lies) | 1.1% | 2.9% | 68.5% | 3 | 0.949 | ✓ | ✗ | ✗ |
| Declaration-consistency rules | 0.4% | 3.4% | 72.2% | 3 | 0.959 | ✗ | ✗ | ✗ |
