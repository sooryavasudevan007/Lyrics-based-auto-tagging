# Frozen models on the TEST split (scored once)

Fitted on train; thresholds tuned on val; CIs: artist bootstrap on test.

| model | thresholds | macro_F1 | macro_F1_lo | macro_F1_hi | micro_F1 | hamming_loss | MAP | MAP_lo | MAP_hi | P@10 | R-precision | ROC-AUC | val_macro_F1 | val_MAP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| popularity | top_n | 0.009 | 0.009 | 0.01 | 0.208 | 0.043 | 0.028 | 0.027 | 0.029 | 0.023 | 0.027 | 0.5 |  |  |
| random | prevalence | 0.027 | 0.025 | 0.028 | 0.08 | 0.05 | 0.028 | 0.027 | 0.029 | 0.022 | 0.027 | 0.502 |  |  |
| tfidf_lr | fixed_0.5 | 0.017 |  |  | 0.061 | 0.026 | 0.119 |  |  | 0.253 | 0.152 | 0.76 |  |  |
| tfidf_lr | tuned_on_val | 0.152 | 0.143 | 0.156 | 0.198 | 0.09 | 0.119 | 0.113 | 0.126 | 0.253 | 0.152 | 0.76 | 0.165 | 0.122 |
| tfidf_svm | fixed_0.5 | 0.038 |  |  | 0.073 | 0.027 | 0.109 |  |  | 0.235 | 0.144 | 0.717 |  |  |
| tfidf_svm | tuned_on_val | 0.147 | 0.137 | 0.151 | 0.178 | 0.101 | 0.109 | 0.104 | 0.115 | 0.235 | 0.144 | 0.717 | 0.161 | 0.113 |
| tfidf_nb | fixed_0.5 | 0.02 |  |  | 0.061 | 0.027 | 0.074 |  |  | 0.146 | 0.088 | 0.597 |  |  |
| tfidf_nb | tuned_on_val | 0.084 | 0.08 | 0.088 | 0.065 | 0.452 | 0.074 | 0.071 | 0.079 | 0.146 | 0.088 | 0.597 | 0.088 | 0.078 |
