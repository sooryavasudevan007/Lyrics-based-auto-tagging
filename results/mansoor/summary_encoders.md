# Mansoor: second sentence encoder (validation split, tuned thresholds)

| model | micro_F1 | macro_F1 | hamming_loss | MAP | P@10 | R-precision | ROC-AUC | fit_s |
|---|---|---|---|---|---|---|---|---|
| tfidf_lr_C3 | 0.2299 | 0.1752 | 0.0759 | 0.1243 | 0.2741 | 0.1595 | 0.7559 | nan |
| minilm_first_C0.1 | 0.2142 | 0.1541 | 0.0819 | 0.103 | 0.2473 | 0.1332 | 0.7321 | nan |
| bge_first_C0.1 | 0.2195 | 0.1546 | 0.0753 | 0.1018 | 0.2366 | 0.134 | 0.732 | 62.1 |
| fusion_tfidf_bge_w0.8 | 0.2552 | 0.1815 | 0.0663 | 0.129 | 0.2848 | 0.1633 | 0.7662 | 0.0 |
| fusion_tfidf_minilm_bge_w0.7 | 0.2631 | 0.1855 | 0.0639 | 0.1329 | 0.2938 | 0.1675 | 0.7707 | 0.0 |
