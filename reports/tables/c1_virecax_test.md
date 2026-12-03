| Dataset | Split | E* | Device | Time source | Time comparison | Offline 100% train_sec | S2 train_sec/update | Speed-up | Macro F1 diff (S2 − offline) | 95% CI | S2 accepted updates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| virecax | test | 5 | Linux x86_64 Intel(R) Xeon(R) CPU @ 2.20GHz x4 | timing runs (offline_timing, s2_e5_timing) | same device | 1429.5000 ± 3.7558 | 5.2629 ± 0.0429 | 271.62× | -0.0200 | [-0.0342, -0.0058] | 4.33 ± 0.47 of 52 (seeds 0, 1, 2: 5/4/4; last v39/v16/v34) |
