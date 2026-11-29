_Negative PPL difference / positive accuracy difference favours the first method. Paired 95% percentile bootstrap, 2,000 resamples._

| pair | metric | diff | ci_lo | ci_hi | excludes_zero |
|---|---|---|---|---|---|
| p3_50 minus p2_50 | WikiText-2 PPL | -0.2137 | -0.2706 | -0.1589 | True |
| p3_50 minus p2_50 | C4-val PPL | -0.1417 | -0.1784 | -0.1087 | True |
| p3_50 minus p2_50 | HellaSwag acc (n=2000) | -0.005 | -0.0105 | 0.0005 | False |
| p3_50 minus p2_50 | HellaSwag acc_norm (n=2000) | 0.001 | -0.0055 | 0.0075 | False |
| p3_75 minus p2_75 | WikiText-2 PPL | -3.832e+04 | -4.291e+04 | -3.41e+04 | True |
| p3_75 minus p2_75 | C4-val PPL | -4.191e+04 | -5.645e+04 | -3.068e+04 | True |
| p3_75 minus p2_75 | HellaSwag acc (n=512) | -0.001953 | -0.02539 | 0.02344 | False |
| p3_75 minus p2_75 | HellaSwag acc_norm (n=512) | -0.005859 | -0.04492 | 0.0332 | False |
| q3_int4budget minus q2_int4 | WikiText-2 PPL | 1.563 | 1.365 | 1.772 | True |
| q3_int4budget minus q2_int4 | C4-val PPL | 1.291 | 1.067 | 1.593 | True |
| q3_int4budget minus q2_int4 | HellaSwag acc (n=2000) | -0.0155 | -0.024 | -0.007 | True |
| q3_int4budget minus q2_int4 | HellaSwag acc_norm (n=2000) | -0.02 | -0.03051 | -0.009988 | True |
| q3_int3budget minus q2_int3 | WikiText-2 PPL | 76.59 | 71.2 | 82.8 | True |
| q3_int3budget minus q2_int3 | C4-val PPL | 52.48 | 46.59 | 59.16 | True |
| q3_int3budget minus q2_int3 | HellaSwag acc (n=2000) | -0.132 | -0.149 | -0.1135 | True |
| q3_int3budget minus q2_int3 | HellaSwag acc_norm (n=2000) | -0.212 | -0.2355 | -0.1915 | True |
