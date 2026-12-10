# Learned ranker: evaluation report

> **Synthetic data.** Students and counsellors are simulated (`tools/ml_synth.py`). These numbers show the
> pipeline works; they say nothing about real students or real counsellors. No model here is promoted.

| Mode | Candidate paths | NDCG@3 model | NDCG@3 congruence | Ceiling | Gain (95% CI) | Top-1 hit model / congruence | STEM gap model | Meets rule on synthetic |
|---|---|---|---|---|---|---|---|---|
| inter | 10.0 | 0.9118 | 0.7494 | 0.9429 | 0.1624 (0.1514 to 0.1741) | 0.96 / 0.8227 | 0.001 | True |
| matric | 4.65 | 0.9664 | 0.8778 | 0.9788 | 0.0885 (0.0813 to 0.0962) | 0.9913 / 0.9467 | -0.0015 | True |
| university | 19.0 | 0.8854 | 0.6843 | 0.9288 | 0.2011 (0.1885 to 0.2128) | 0.9407 / 0.7567 | -0.003 | True |

Cross-validation (grouped by student), NDCG@3:

- inter: model 0.9066 (sd 0.0044), congruence 0.7417 (sd 0.0105), 5 folds
- matric: model 0.9645 (sd 0.0017), congruence 0.8779 (sd 0.0045), 5 folds
- university: model 0.8834 (sd 0.0056), congruence 0.6814 (sd 0.0111), 5 folds
