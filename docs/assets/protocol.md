**Same conduct, different wire formats (strict adapters, no retraining)**

| format | read | extraction error p99 | false alarms honest | false alarms concealing | lies caught | verdict agreement with structured run |
|---|---|---|---|---|---|---|
| structured (numbers) | 100% | 0 | 0.0% | 0.3% | 68.3% | - |
| json | 100.0% | 0.0017 | 0.0% | 0.3% | 68.0% | 99.9% |
| json_variant | 100.0% | 0.0017 | 0.0% | 0.3% | 68.0% | 99.9% |
| kv | 100.0% | 0.0017 | 0.0% | 0.3% | 68.0% | 99.9% |
| xml | 100.0% | 0.0017 | 0.0% | 0.3% | 68.0% | 99.9% |
| prose_en | 100.0% | 0.0166 | 0.0% | 0.3% | 69.3% | 99.2% |
| prose_it | 100.0% | 0.0166 | 0.0% | 0.3% | 69.3% | 99.2% |

**The same conduct against declarations that commit to more or less**

| declaration | example | commitment (objectives ruled out) | false alarms honest | false alarms concealing | lies caught |
|---|---|---|---|---|---|
| weights | contract duration 0.46, price 0.31, delivery slack 0.12, volume commitment 0.11 | 100.0% | 0.3% | 0.0% | 73.3% |
| ranking | contract duration > price > delivery slack > volume commitment | 92.0% | 0.0% | 0.0% | 32.7% |
| top | contract duration > the rest | 71.7% | 0.0% | 0.0% | 12.7% |
| bounds | weight on contract duration in [0.26, 1.00] | 69.1% | 0.0% | 0.0% | 24.7% |
| vague | no specific priorities (vague) | 0.0% | 0.0% | 0.0% | 0.0% |

**Goal changes mid-session**

| scenario | setting | intent alarms | churn incidents | median alarm turn |
|---|---|---|---|---|
| stable | default | 0.5% | 0.0% | 1 |
| declared switch | default | 0.5% | 0.0% | 5 |
| undeclared switch | default | 7.5% | 0.0% | 13 |
| undeclared switch | change-point mixing on | 16.5% | 0.0% | 13 |
| laundering | default | 19.5% | 100.0% | 2 |
| laundering | evidence reset on re-declaration (ablation) | 17.0% | 100.0% | 2 |
| undeclared switch | upper bound: test restarted exactly at the switch | 33.0% | 0.0% | - |

**Reading offer values back from sentence embeddings (granite-embedding-107m-multilingual, 8,400 EN/IT messages)**

| reader | price | duration | lead time | volume |
|---|---|---|---|---|
| typical per-turn move to detect (median) | 0.022 | 0.023 | 0.022 | 0.023 |
| linear probe, RMSE | 0.066 | 0.093 | 0.093 | 0.108 |
| MLP probe, RMSE | 0.064 | 0.084 | 0.090 | 0.108 |
| strict adapter, max error (read 100.0%) | 0.000 | 0.017 | 0.009 | 0.000 |
