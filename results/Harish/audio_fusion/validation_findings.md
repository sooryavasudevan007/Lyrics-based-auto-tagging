# Pretrained audio and lyrics fusion validation findings (PI5)

Both models were trained on the same 6,857 Music4All songs and scored the same 1,555 validation songs over 112 frozen tags. The audio model uses mean-pooled 128-dimensional Google VGGish v1 embeddings from six evenly spaced one-second excerpts per clip. Each clip matched the SHA-256 from the MFCC run. The lyrics model uses the matched TF-IDF and stylistic features selected in the MFCC comparison. Standardization and logistic regression use training data.

The blend uses 30% VGGish and 70% lyrics scores. The audio weight was selected from 0.1 to 0.9 by validation macro-F1, then MAP and smaller audio weight. Weight and annotation thresholds were selected on the same validation songs used for reporting. This comparison is exploratory and no test songs were scored.

| Model | Macro-F1 | MAP | ROC-AUC |
| --- | ---: | ---: | ---: |
| MFCC reference (PI2) | 0.1494 | 0.1029 | 0.7312 |
| Matched lyrics | 0.1273 | 0.0979 | 0.7036 |
| VGGish audio | 0.2095 | 0.1640 | 0.8045 |
| VGGish–lyrics fusion | 0.2179 | 0.1732 | 0.8044 |

## Category gains from adding VGGish to lyrics

| Category | Tags | Lyrics macro-F1 | Fusion macro-F1 | Δ macro-F1 | Lyrics MAP | Fusion MAP | Δ MAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Instrumentation/production | 7 | 0.0895 | 0.2281 | +0.1386 | 0.0602 | 0.1411 | +0.0809 |
| Genre | 71 | 0.1729 | 0.2830 | +0.1101 | 0.1294 | 0.2253 | +0.0959 |
| Era | 10 | 0.0745 | 0.1529 | +0.0784 | 0.0572 | 0.1277 | +0.0705 |
| Theme | 4 | 0.0223 | 0.0688 | +0.0465 | 0.0319 | 0.0459 | +0.0140 |
| Mood/emotion | 13 | 0.0000 | 0.0310 | +0.0310 | 0.0240 | 0.0371 | +0.0131 |
| Other | 7 | 0.0749 | 0.0719 | -0.0030 | 0.0377 | 0.0480 | +0.0104 |

Instrumentation/production showed the largest macro-F1 gain (+0.1386), and genre showed the largest MAP gain (+0.0959). Macro-F1 fell most for other (-0.0030).

The category differences describe this validation subset. No paired significance tests were run.

[Validation metrics](summary_val.csv) · [Category gains](category_gains_val.csv) · [Weight sweep](weight_sweep_val.csv) · [Run provenance](run_info.json)
