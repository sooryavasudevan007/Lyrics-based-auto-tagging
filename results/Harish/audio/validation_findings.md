# Matched audio and lyrics validation findings

Both one-vs-rest logistic regression models trained on the same 6,857 songs and scored the same 1,555 validation songs. Audio uses MFCC and spectral summaries. The lyrics comparison uses the matched TF-IDF and stylistic model selected by validation macro-F1. F1 uses per-tag thresholds tuned on these same validation songs. MAP and ROC-AUC use the raw ranking scores.

## Category comparison (PI3)

| Tag category | Tags | Observed positive labels | Macro-F1 audio / lyrics | MAP audio / lyrics | ROC-AUC audio / lyrics |
| --- | ---: | ---: | ---: | ---: | ---: |
| Genre | 71 | 3,745 | .191 / .173 | .132 / .129 | .765 / .733 |
| Instrumentation/production | 7 | 332 | .145 / .089 | .103 / .060 | .737 / .638 |
| Era | 10 | 306 | .102 / .074 | .066 / .057 | .739 / .650 |
| Mood/emotion | 13 | 104 | .036 / .000 | .022 / .024 | .608 / .636 |
| Theme | 4 | 36 | .051 / .022 | .021 / .032 | .673 / .831 |
| Other | 7 | 219 | .065 / .075 | .041 / .038 | .612 / .595 |

Audio led on all three metrics shown for genre and instrumentation/production, with the largest macro-F1 gain in instrumentation/production (+.055). Lyrics ranked theme and mood/emotion tags better on MAP and ROC-AUC, while audio achieved higher tuned macro-F1 for both categories. The theme result is based on four tags with 1–21 positives each. One mood/emotion tag has zero validation positives and undefined ROC-AUC. Support counts are song–tag pairs, so one song can contribute more than once. These descriptive validation results do not establish statistical significance or test performance.

Sources: [category comparison](per_category_comparison.csv) and [per-tag support](audio_mfcc_lr_tuned_on_val_per_tag.csv).

## Disagreement examples (PI4)

A disagreement means exactly one model predicts the tag using its own tuned threshold. The three largest counts out of 1,555 validation songs were soundtrack (1,229, 79.0%), cover (985, 63.3%), and british (767, 49.3%). Their observed positive counts were 28, 35, and 113, respectively.

| Tag | Artist | Music4All ID | Observed tag | Audio score | Lyrics score |
| --- | --- | --- | ---: | ---: | ---: |
| soundtrack | Red Lorry Yellow Lorry | `01UK70YxnzhjXY29` | 0 | .0085 | .0170 |
| cover | Etta James | `04La8lPgQyShB5dr` | 0 | .0107 | .0659 |
| british | Little Mix | `0eYMyFT6MQ11hm68` | 1 | .0110 | .0716 |

These rows come from the [disagreement export](modality_disagreements.csv). Raw score ordering alone cannot identify which model predicted the tag because thresholds differ. The high disagreement counts relative to observed positives warrant checking threshold behavior. An observed 0 records an absent annotation and may include plausible predictions. These are examples verified against the saved predictions and annotations. Listening and lyric inspection would be needed to explain the cues behind individual decisions.
