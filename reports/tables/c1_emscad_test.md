| Dataset | Split | E* | Device | Time source | Time comparison | Offline 100% train_sec | S2 train_sec/update | Speed-up | Macro F1 diff (S2 − offline) | 95% CI | S2 accepted updates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| emscad | test | 5 | Linux x86_64 Intel(R) Xeon(R) CPU @ 2.20GHz x4 | timing runs (offline_timing, s2_e5_timing) | same device | 1214.9770 ± 343.0210 | 5.2524 ± 0.0143 | 231.32× | -0.0490 | [-0.0695, -0.0289] | 5.33 ± 0.47 of 52 (seeds 0, 1, 2: 6/5/5; last v46/v23/v12) |
