# Results from an earlier run (dataset not recorded)

These numbers were in the README. The dev split had 174 memes (59 harmful) and
the train split 3,008 rows (35.3 % harmful), which matches HarMeme-COVID with
`--positive any`, not Facebook Hateful Memes (500 dev_seen). **Confirm with
`python3 -m data.dataset_info` on the folder that was used before quoting them.**

Frozen validation threshold 0.46.

| Model | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| A text only | 62.1 % | 46.5 % | 79.7 % | 58.8 % | 72.4 % | 55.3 % |
| B image only | 73.0 % | 56.3 % | 91.5 % | 69.7 % | 87.6 % | 70.5 % |
| C text + image | 73.6 % | 57.0 % | 89.8 % | 69.7 % | 85.0 % | 67.2 % |
| D C + policy features | 71.3 % | 54.4 % | 94.9 % | 69.1 % | 84.7 % | 66.3 % |
| fusion (final, chosen on validation) | 69.5 % | 53.1 % | 88.1 % | 66.2 % | 82.1 % | 62.5 % |

The fusion model over-flags: 56 % of dev memes predicted harmful against 33.9 %
truly harmful (46 false positives, 7 false negatives).
