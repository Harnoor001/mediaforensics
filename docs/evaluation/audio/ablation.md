# Speech probe: layer and pooling ablation

ROC-AUC of clip scores. Each row is a probe fitted on the same training windows with `C` chosen on validation. **Selection uses the 'validation-only systems' column** (systems never used for training); test columns are shown for information and were not used to choose.

| Features | Dim | Validation | Val-only systems | ASVspoof 2019 held-out | ASVspoof 5 held-out | MLAAD held-out | In-the-Wild |
|---|---|---|---|---|---|---|---|
| last layer | 2,048 | 0.985 | 0.975 | 0.744 | 0.953 | 0.973 | 0.937 |
| layer 3 | 2,048 | 0.986 | 0.980 | 0.669 | 0.953 | 0.984 | 0.934 |
| layer 4 | 2,048 | 0.990 | 0.984 | 0.748 | 0.969 | 0.994 | 0.959 |
| layer 6 | 2,048 | 0.992 | 0.986 | 0.828 | 0.966 | 0.998 | 0.975 |
| layer 8 | 2,048 | 0.990 | 0.983 | 0.727 | 0.976 | 0.995 | 0.974 |
| layer 9 | 2,048 | 0.987 | 0.978 | 0.725 | 0.981 | 0.994 | 0.967 |
| layer 12 | 2,048 | 0.982 | 0.971 | 0.719 | 0.982 | 0.989 | 0.952 |
| layer 18 | 2,048 | 0.984 | 0.973 | 0.710 | 0.980 | 0.983 | 0.964 |
| layers 3-9 (every 3) | 6,144 | 0.994 | 0.987 | 0.771 | 0.984 | 0.998 | 0.980 |
| **layers 4, 6, 8** | 6,144 | 0.994 | 0.988 | 0.790 | 0.981 | 0.999 | 0.981 |
| layers 2-8 (every 2) | 8,192 | 0.994 | 0.988 | 0.802 | 0.983 | 0.999 | 0.983 |
| layers 3-9 (every 3, mean only) | 3,072 | 0.992 | 0.984 | 0.768 | 0.984 | 0.997 | 0.981 |
| layers 6, 12, 18, 24 | 8,192 | 0.992 | 0.985 | 0.774 | 0.977 | 0.996 | 0.978 |
| layers 4-12 (every 2) | 10,240 | 0.994 | 0.986 | 0.773 | 0.986 | 0.999 | 0.979 |
| layers 6, 12, 18, 24 (mean only) | 4,096 | 0.990 | 0.982 | 0.762 | 0.984 | 0.995 | 0.978 |
| layers 6, 12, 18, 24 (std only) | 4,096 | 0.987 | 0.977 | 0.798 | 0.961 | 0.989 | 0.964 |
