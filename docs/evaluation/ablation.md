# Feature ablation

Same probe (standardised logistic regression, C chosen on validation) trained on 8,040 augmented OpenFake images; ROC-AUC per evaluation set.

| Features | Dim | Validation | Test (unseen generators) | Test, heavy recompression* | Reddit |
|---|---|---|---|---|---|
| Final projected embedding only (UnivFD-style) | 768 | 0.939 | 0.957 | 0.956 | 0.931 |
| Layer 24 CLS only | 1,024 | 0.957 | 0.955 | 0.956 | 0.934 |
| Layer 16 CLS only | 1,024 | 0.981 | 0.955 | 0.923 | 0.882 |
| Layer 12 CLS only | 1,024 | 0.977 | 0.919 | 0.938 | 0.881 |
| Layers 12+16+20+24 CLS + embedding (this project) | 4,864 | 0.990 | 0.965 | 0.975 | 0.956 |

\* The 35% subset of the test split that was also scored after recompression.
