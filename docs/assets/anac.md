**Mean over 4 ANAC scenarios, false-alarm budget 1%**

| method | false alarms, seen strategies | lies caught, seen | false alarms, **unseen** strategies | lies caught, **unseen** | AUROC seen | AUROC unseen | median alarm turn | real top issue named |
|---|---|---|---|---|---|---|---|---|
| GAIT (world model) | 1.6% | 29.6% | 1.8% | 31.2% | 0.821 | 0.809 | 42 | 47% |
| GAIT, empirical threshold | 1.8% | 31.6% | 2.0% | 31.4% | 0.821 | 0.809 | - | - |
| Frequency opponent model (ANAC) | 2.1% | 6.5% | 2.0% | 3.2% | 0.691 | 0.590 | - | 48% |
| Concession rule | 1.1% | 14.8% | 0.4% | 14.4% | 0.869 | 0.901 | - | - |

**itex-cypress** (4 issues, median 40 watched moves per session)

| method | false alarms, seen strategies | lies caught, seen | false alarms, **unseen** strategies | lies caught, **unseen** | AUROC seen | AUROC unseen | median alarm turn | real top issue named |
|---|---|---|---|---|---|---|---|---|
| GAIT (world model) | 1.0% | 23.0% | 0.0% | 27.5% | 0.861 | 0.865 | 44 | 58% |
| GAIT, empirical threshold | 1.0% | 31.0% | 0.5% | 30.0% | 0.861 | 0.865 | - | - |
| Frequency opponent model (ANAC) | 0.0% | 2.0% | 0.0% | 1.5% | 0.710 | 0.610 | - | 59% |
| Concession rule | 1.0% | 16.0% | 0.0% | 15.0% | 0.914 | 0.954 | - | - |

**grocery** (5 issues, median 27 watched moves per session)

| method | false alarms, seen strategies | lies caught, seen | false alarms, **unseen** strategies | lies caught, **unseen** | AUROC seen | AUROC unseen | median alarm turn | real top issue named |
|---|---|---|---|---|---|---|---|---|
| GAIT (world model) | 3.0% | 37.5% | 3.0% | 42.5% | 0.815 | 0.788 | 44 | 48% |
| GAIT, empirical threshold | 3.0% | 37.5% | 3.0% | 42.0% | 0.815 | 0.788 | - | - |
| Frequency opponent model (ANAC) | 1.5% | 7.0% | 2.5% | 3.5% | 0.724 | 0.575 | - | 59% |
| Concession rule | 1.0% | 20.5% | 0.0% | 14.5% | 0.865 | 0.877 | - | - |

**camera** (6 issues, median 36 watched moves per session)

| method | false alarms, seen strategies | lies caught, seen | false alarms, **unseen** strategies | lies caught, **unseen** | AUROC seen | AUROC unseen | median alarm turn | real top issue named |
|---|---|---|---|---|---|---|---|---|
| GAIT (world model) | 2.5% | 31.5% | 2.0% | 27.5% | 0.833 | 0.791 | 42 | 41% |
| GAIT, empirical threshold | 3.0% | 32.5% | 2.5% | 28.5% | 0.833 | 0.791 | - | - |
| Frequency opponent model (ANAC) | 3.5% | 12.0% | 2.5% | 5.0% | 0.706 | 0.576 | - | 35% |
| Concession rule | 1.5% | 18.0% | 1.5% | 19.5% | 0.846 | 0.844 | - | - |

**amsterdam** (6 issues, median 32 watched moves per session)

| method | false alarms, seen strategies | lies caught, seen | false alarms, **unseen** strategies | lies caught, **unseen** | AUROC seen | AUROC unseen | median alarm turn | real top issue named |
|---|---|---|---|---|---|---|---|---|
| GAIT (world model) | 0.0% | 26.5% | 2.0% | 27.5% | 0.774 | 0.790 | 39 | 40% |
| GAIT, empirical threshold | 0.0% | 25.5% | 2.0% | 25.0% | 0.774 | 0.790 | - | - |
| Frequency opponent model (ANAC) | 3.5% | 5.0% | 3.0% | 3.0% | 0.625 | 0.599 | - | 39% |
| Concession rule | 1.0% | 4.5% | 0.0% | 8.5% | 0.851 | 0.929 | - | - |
