# Archive: approaches tried and dropped

Each notebook adds one idea to the step 2 features and compares it with the reference (LightGBM on the step 2
features) using the **same validation protocol** as step 3 (user groups, training dates ≤ V − 10 days). The
shared code is in `common.py`. Run the notebooks from this folder, after steps 1 and 2.

| Notebook | Idea |
|---|---|
| `01_risk_scores` | risk scores built from P(next page = Cancel) per (page, level) |
| `02_decay_counts` | exponentially decaying counts instead of time windows |
| `03_page_level_model` | intermediate model at the level of each page visit, aggregated per user |
| `04_rnn_sequences` | GRU on the last 200 raw events + features (requires `torch`) |
| `05_other_models_and_blends` | CatBoost and rank blends of LightGBM / XGBoost / CatBoost |
| `06_alternative_targets` | training on churn-or-inactivity or on a 14-day horizon |

None of them improved balanced accuracy by more than 0.008, for a much higher complexity, so the final model
keeps the simple features and a single LightGBM.
