# Mansoor: fine-tuned MiniLM (Obj. 1 PI5; validation split, tuned thresholds)

| model | micro_F1 | macro_F1 | macro_F1_fixed_0.5 | hamming_loss | MAP | P@10 | R-precision | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| tfidf_lr_C3 | 0.2299 | 0.1752 | 0.03 | 0.0759 | 0.1243 | 0.2741 | 0.1595 | 0.7559 |
| minilm_first_C0.1 | 0.2156 | 0.1541 | 0.0414 | 0.0808 | 0.103 | 0.2473 | 0.1333 | 0.7321 |
| minilm_finetuned_ep2 | 0.2596 | 0.1847 | 0.0431 | 0.0668 | 0.1303 | 0.275 | 0.1632 | 0.7942 |
| fusion_tfidf_finetuned_w0.6 | 0.2656 | 0.1985 | 0.0286 | 0.0677 | 0.1452 | 0.3089 | 0.1803 | 0.7982 |

Epochs (validation, tuned thresholds):

| epoch | macro_F1_tuned | MAP | ROC-AUC | train_s_cum | val_predict_s |
|---|---|---|---|---|---|
| 1 | 0.1707 | 0.1198 | 0.7815 | 6772.5 | 250.2 |
| 2 | 0.1847 | 0.1303 | 0.7942 | 13108.2 | 261.2 |
