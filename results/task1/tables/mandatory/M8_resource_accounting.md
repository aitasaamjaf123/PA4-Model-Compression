_All execution is dense FP16 (zero-masked / fake-quantized weights). Theoretical ratios come from the byte models; measured ratios show that no speedup or VRAM reduction is obtained without sparse / low-bit kernels._

| condition | achieved_sparsity | representation | packed_or_sparse_MB | dense_fp16_MB | theoretical_size_ratio | compress_s | peak_alloc_MB | prefill_short_ms | prefill_long_ms | decode_ms_per_tok | measured_decode_ratio_vs_fp16 | measured_peak_ratio_vs_fp16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 2.224e-06 | dense FP16 | 2944 | 2944 | 1 | 2.272e-05 | 3535 | 136.1 | 852.5 | 35.41 | 1 | 1 |
| p1_25 | 0.25 | unstructured 16-bit sparse (mask bit + FP16 nonzeros) | 2476 | 2944 | 0.8409 | 8.799 | 3535 | 131.8 | 850.6 | 36.01 | 1.017 | 1 |
| p1_50 | 0.5 | unstructured 16-bit sparse (mask bit + FP16 nonzeros) | 1851 | 2944 | 0.6287 | 8.848 | 3535 | 129.7 | 836 | 36.65 | 1.035 | 1 |
| p1_75 | 0.75 | unstructured 16-bit sparse (mask bit + FP16 nonzeros) | 1226 | 2944 | 0.4165 | 8.865 | 3535 | 126.1 | 815.2 | 36.69 | 1.036 | 1 |
| p2_25 | 0.25 | unstructured 16-bit sparse (mask bit + FP16 nonzeros) | 2476 | 2944 | 0.8409 | 8.953 | 3535 | 131.2 | 843 | 36.73 | 1.037 | 1 |
| p2_50 | 0.5 | unstructured 16-bit sparse (mask bit + FP16 nonzeros) | 1851 | 2944 | 0.6287 | 8.924 | 3535 | 129.7 | 827.9 | 36.48 | 1.03 | 1 |
| p2_75 | 0.75 | unstructured 16-bit sparse (mask bit + FP16 nonzeros) | 1226 | 2944 | 0.4165 | 8.96 | 3535 | 122.9 | 803.8 | 36.73 | 1.037 | 1 |
| p3_50 | 0.5 | unstructured 16-bit sparse (mask bit + FP16 nonzeros) | 1851 | 2944 | 0.6287 | 200.3 | 3535 | 129.3 | 832.9 | 35.81 | 1.011 | 1 |
| p3_75 | 0.75 | unstructured 16-bit sparse (mask bit + FP16 nonzeros) | 1226 | 2944 | 0.4165 | 192.1 | 3535 | 122.7 | 806.4 | 36.56 | 1.033 | 1 |
| s24_50 | 0.5 | unstructured 16-bit sparse (mask bit + FP16 nonzeros) | 1851 | 2944 | 0.6287 | 17.77 | 3535 | 130.2 | 829.9 | 35.88 | 1.013 | 1 |
| q1_int8 | 0.008892 | group-wise packed INT (G=128) + FP16 scale/zero-point | 1734 | 2944 | 0.5889 | 7.261 | 3535 | 138 | 863.9 | 36.11 | 1.02 | 1 |
| q1_int4 | 0.1495 | group-wise packed INT (G=128) + FP16 scale/zero-point | 1109 | 2944 | 0.3767 | 7.255 | 3535 | 136.4 | 853.1 | 36.08 | 1.019 | 1 |
| q1_int3 | 0.3111 | group-wise packed INT (G=128) + FP16 scale/zero-point | 953 | 2944 | 0.3237 | 7.243 | 3535 | 136.4 | 852.7 | 35.46 | 1.001 | 1 |
| q2_int8 | 0.00945 | group-wise packed INT (G=128) + FP16 scale/zero-point + FP16 o_proj channel scales | 1734 | 2944 | 0.5889 | 24.63 | 3536 | 137.1 | 861 | 36.32 | 1.026 | 1 |
| q2_int4 | 0.1571 | group-wise packed INT (G=128) + FP16 scale/zero-point + FP16 o_proj channel scales | 1109 | 2944 | 0.3767 | 25.77 | 3536 | 136.1 | 861.1 | 36.72 | 1.037 | 1 |
| q2_int3 | 0.3244 | group-wise packed INT (G=128) + FP16 scale/zero-point + FP16 o_proj channel scales | 953.1 | 2944 | 0.3237 | 24.15 | 3536 | 135.5 | 850.4 | 36.82 | 1.04 | 1 |
| q3_int4budget | 0.1952 | group-wise packed INT (G=128) + FP16 scale/zero-point + FP16 o_proj channel scales | 1109 | 2944 | 0.3767 | 28.64 | 3536 | 136 | 858.2 | 36.05 | 1.018 | 1 |
| q3_int3budget | 0.3685 | group-wise packed INT (G=128) + FP16 scale/zero-point + FP16 o_proj channel scales | 953.1 | 2944 | 0.3237 | 3.638 | 3536 | 134.1 | 850.6 | 36.18 | 1.022 | 1 |
