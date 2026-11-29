| comparison | budget | target | achieved | ok | note |
|---|---|---|---|---|---|
| P3 vs P2/P1 @ 50% | zeroed eligible weights | 655097856 | 655097856 | True | M=7, lambda=0.2 |
| P3 vs P2/P1 @ 75% | zeroed eligible weights | 982646784 | 982646784 | True | M=3, lambda=0.2 |
| Q3 vs Q2 INT4 | packed bytes (metadata + o_proj scales + FP16 excluded) | 1163164672 | 1163164672 | True | slack 0 B |
| Q3 vs Q2 INT3 | packed bytes (metadata + o_proj scales + FP16 excluded) | 999390208 | 999390208 | True | slack 0 B |
