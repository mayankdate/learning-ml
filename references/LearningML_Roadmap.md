# LearningML roadmap (December 2026)

This file records three things: the new LLM track (notebooks 21–26), a review of the
existing scripts and notebooks, and which ideas from Stefan Jansen's
[machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading)
repo are worth bringing in.

---

## 1. The new LLM track (Python notebooks 21–26)

Read them in order. Each one builds on the one before and generates its own fictional
clinical notes, so none of them need the R data file.

| # | Notebook | What you learn | Needs a download? |
|---|---|---|---|
| 21 | `21. LLM_Tokenization.ipynb` | How text becomes numbers. Character, word and subword tokens. You build Byte-Pair Encoding (BPE) from scratch, then compare it with GPT-2's and SmolLM2's tokenizers. Why tokens drive cost, context limits and spelling mistakes. | Small (tokenizers only) |
| 22 | `22. LLM_Transformer_From_Scratch.ipynb` | What "training an LLM" means. Attention worked out by hand, then a tiny GPT (about 0.8M parameters) trained on clinical notes, with loss curves and text generation. How pre-training, instruction tuning and preference tuning turn this into a chat model. | No |
| 23 | `23. LLM_Using_Open_Models.ipynb` | Running a real open-weights model on your own PC. Memory maths, next-token probabilities, writing `generate` by hand, sampling settings, base vs instruct models, chat templates, JSON extraction, quantization. | ~0.7 GB per model |
| 24 | `24. LLM_Fine_Tuning_LoRA.ipynb` | Fine-tuning vs LoRA. LoRA built by hand with two small matrices, then LoRA-tuning SmolLM2 to turn notes into JSON, with before-and-after scores. | ~0.7 GB |
| 25 | `25. LLM_RAG_From_Scratch.ipynb` | Retrieval-Augmented Generation end to end. Chunking, BM25 keyword search, dense embeddings, hybrid search, recall@k and MRR, grounded answers with citations, prompt injection. | ~0.8 GB |
| 26 | `26. LLM_Harness_and_Agents.ipynb` | What a "harness" is (the code around a model, like Claude Code). You build one from scratch: tools, the loop, guardrails, approval for actions, logging, evals and context limits. | ~0.7 GB |

The default model is `HuggingFaceTB/SmolLM2-360M-Instruct`. It fits easily on the RTX 4060
and also runs on CPU. Every notebook has one config cell where you can swap in a newer
small model, and a `QUICK_RUN` flag that keeps each notebook to a few minutes.

**Where 16–20 fit.** 16 (NLP) and 17 (embeddings) are useful warm-ups before 21. 18
(prompting an API model) pairs well with 23. Notebooks 19 and 20 are still empty; see
section 4 for what to do with them.

---

## 2. Review of the existing scripts and notebooks

**Status: fixed (December 2026).** The items under "Fix first" and "Fix next" below were
addressed, and notebooks 16–18 were split into short markdown + code steps. Every R script
(00–15) and notebook (16–26) was then run end to end on Linux with R 4.3.3 (ggplot2 4.0.5,
xgboost 3.2.1) and Python 3.13. Running them turned up a few more problems, also fixed:

- `vip` (loaded by 02, never used) was removed from CRAN in July 2026, so 02 stopped at
  install. It is no longer loaded.
- `SHAPforxgboost`'s summary plot fails with current xgboost/ggplot2; 04 now computes SHAP
  with `predict(..., predcontrib = TRUE)` and draws the plot itself. xgboost 3.x names the
  baseline column `(Intercept)` instead of `BIAS`; 04 and 11 handle both.
- The new k-NN in 05 crashes R for k above ~400 (a fixed buffer in caret's C code), so its
  k grid stops at 401.
- 04 copied XGBoost's accuracy, precision and recall into the GBM row that 15 reads; GBM now
  shows NA there.
- The review's claim that `as.character(arima_model)` is garbled was wrong (it prints
  "ARIMA(p,d,q)..."); 10 uses it in both titles.

Notebook 18's live OpenAI calls were not run (no key here); everything else in it was.
The "Modernise" items other than ggplot2 and the notebook setup cells are still open.

### Fix first (bugs that change results or stop a script)

| Where | Problem | Fix |
|---|---|---|
| `05. KNN_SVM.R` | It is a copy of `06. Neural_Network.R`: it has no KNN or SVM code and writes to `Outputs/Neural_Network`. RunAllScripts therefore trains the neural net twice. | Rewrite 05 with real k-NN (`kknn` or `class::knn`, tune k on scaled features) and SVM (`e1071` or `kernlab` with probabilities). |
| `15. Model_Comparison.R` L82–89 | It looks for `results_knn.rds` and `results_svm.rds`. Those never exist, so KNN and SVM are silently left out. | Fix after 05 is rewritten. Save test labels once instead of re-splitting. |
| `02` L466,471; `05`/`06` L463 | They read from stale paths (`Outputs/05_Logistic_Regression/`, `test_predictions_xgb.rds`), so comparison plots silently skip. | Point them at `Outputs/Logistic_Regression/` and `test_predictions_xgboost.rds`. |
| `12. Ensemble_SuperLearner.R` L300–320 | Ensemble weights are chosen using **test-set** AUC, then scored on the same test set. That is leakage. | Use the out-of-fold predictions the script already builds. |
| `04. GradientBoosting_XGBoost.R` L73,84,456 | `tree_method = "gpu_hist"` was removed in XGBoost 2+. The comment that CRAN builds have GPU support on Windows is wrong. | Use `device = "cuda", tree_method = "hist"` and correct the comment. |
| `01`–`06` (Youden threshold) | The decision threshold is picked on the test set, then precision, recall and F1 are reported on that same test set. This flatters the results. | Pick it on training out-of-fold predictions, or label it clearly as a shortcut. |
| `14` L530, `15` L358, `09` L342 | `ggrepel` and `broom` are used but not loaded. | Add them to `pacman::p_load`. |
| All R scripts | `setwd(... rstudioapi ...)` only works inside RStudio. | Use `here::here()` (or a check for `Data/`) with a comment. |
| `10. Time_Series.R` L424, L743 | `paste0(..., arima_model)` pastes a whole model object into the plot title. | Use `forecast::arima.string(arima_model)`. |
| `07. Unsupervised.R` L58 | 8 colours, but k can go up to 10, which makes the plot error. | Add colours or cap k at 8. |
| `16` and `18` notebooks | The text the model reads contains the answer ("known cardiovascular disease" when predicting heart disease). That is label leakage, so the scores are meaningless. | Remove the disease sentence from the notes, or predict something else. |
| `16`–`18` notebooks | They load `Data/...` relative to the notebook's folder, so loading fails when run from `Scripts/`. The CSV fallback is never written. | Resolve the project root as notebooks 21–26 do, and raise a clear "run 00 first" error. |

### Fix next (explanations that are wrong or misleading)

- **11 Model Interpretation** (L239–244, L758): XGBoost SHAP values are in **log-odds**, not
  percentage points. "+0.15 = 15% more risk" is wrong. Partial dependence plots hide
  differences between patients; add ICE plots.
- **13 Causal ML** (L147–150): BMI, blood pressure, cholesterol and glucose are probably
  *results* of smoking (mediators), not causes of it. Adjusting for them biases the effect.
  It also never names the assumptions behind a causal claim (no hidden confounders,
  positivity, consistency), and "Double ML" is promised but not shown.
- **10 Time Series**: the ADF test already adjusts for trend; `tsCV(window = 36)` is a
  rolling window, not an expanding one; and a comment says "stepwise" where the code says
  `stepwise = FALSE`.
- **09 Survival**: the Cox model is scored on its own training data and the random survival
  forest out-of-bag, so the comparison isn't fair. The data are proportional-hazards by
  construction, so the "when PH fails" lesson never happens.
- **12 Ensemble**: "it can't do worse than the best model" is only true in theory, and this
  is stacking rather than a true Super Learner.
- **14 Deep Learning Concepts**: the attention and LSTM-gate numbers are invented (label them
  illustrative); the GPT-4 parameter count is a rumour; the interpretability axis labels
  contradict the plot. Notebook 22 now teaches real attention.
- **03 Random Forest**: `mtry` is tuned on accuracy with 6% prevalence (mostly noise); the
  train-vs-test "overfitting check" predicts on training rows (use out-of-bag votes).
- **00 data script**: fasting glucose, medication count and cost are partly *caused by*
  disease. Add a "leakage trap" comment so learners know why they are excluded.
- **17 Embeddings**: similarity thresholds and the "~0.85" claim are hard-coded, not
  measured; FAISS `IndexFlatIP` is exact search, not hashing. The RAG step promised for
  notebook 18 never happens; notebook 25 now does it.
- **18 Generative AI**: model names, prices and the context-window chart are out of date; the
  "prompt strategy tradeoffs" chart plots made-up numbers; the fine-tuning file format shown
  is the legacy one. Notebooks 23–24 now cover local models and LoRA.

### Modernise (worth doing when you next touch the script)

- ggplot2 4.x: `geom_errorbarh()` → `geom_errorbar(orientation = "y")` (01, 09, 13, 15).
- `randomForest` → `ranger` (faster, permutation importance built in).
- `SHAPforxgboost`/`lime` are lightly maintained: `predict(..., predcontrib = TRUE)` plus
  `shapviz` is the safer route.
- Notebooks 16–18: replace the commented `!pip install` cells with a "run `uv sync`" note;
  split the 5 giant code cells into short markdown + code steps like 21–26.

### Missing topics a learner would benefit from

Calibration (Brier score, calibration plots) for every risk model; class-imbalance handling
(6% prevalence); PR-AUC; confidence intervals for model comparisons (bootstrap or DeLong).

---

## 3. What to take from machine-learning-for-trading

The repo is MIT-licensed, so code may be adapted with its copyright notice kept. Most of it
calls the author's own `ml4t-*` libraries and finance datasets, so rewriting the ideas on
our health data is cleaner than copying. About half the book (market data, backtesting,
portfolios, execution, live trading) is trading-only and not worth bringing in.

General lessons worth adding, in priority order:

| Idea | Source chapter | Proposed home | Language |
|---|---|---|---|
| **Leakage-safe validation**: grouped (by patient) and time-ordered CV, nested CV for tuning, preprocessing fitted inside each fold only | Ch 6, 7, 11 | New script `27. Validation_and_Leakage.R` | R (`rsample`/tidymodels) |
| **Uncertainty**: conformal prediction ("risk between X and Y, guaranteed 90% of the time") and calibration | Ch 11 | New script `28. Conformal_and_Calibration.R` | R (`probably`) |
| **Synthetic data done properly**: bootstrap and parametric baselines, then a deep generator; judge it by "train on synthetic, test on real" and privacy checks | Ch 5 | Fill empty notebook `19. Synthetic_Data_Generation.ipynb` | Python |
| **Autoencoders**: compress features, reconstruction error as an anomaly score (bridges 07 and 08) | Ch 14 | New notebook `29. Autoencoders.ipynb` | Python (PyTorch) |
| **RAG evaluation, hybrid retrieval, RAG security** | Ch 22 | Already built into notebook 25 | – |
| **Agents: ReAct loop, tool contracts, memory** | Ch 24 | Already built into notebook 26 | – |
| Drift monitoring and experiment tracking (MLflow) | Ch 26 | Later, optional | Python |

Kalman filters and spectral features (Ch 9) and the word2vec-to-BERT ladder (Ch 10) are
optional extras for 10 and 16.

---

## 4. Suggested next steps

1. Fill notebook 19 with the synthetic-data lesson above. Notebook 20 (Agentic AI) is now
   covered by 26; either delete 20 or make it a short API-based follow-up to 26 using a
   provider's native tool calling.
2. Add 27 (validation and leakage) and 28 (conformal and calibration), the two trading-repo
   ideas with the most value for health models.
3. Work through the remaining "Modernise" items (for example `randomForest` → `ranger`).
