# ============================================================ #
# 11 — Model Interpretation: Opening the Black Box
# ============================================================ #
# Purpose: Teach model-agnostic interpretation methods.
#   ML models like XGBoost make great predictions, but HOW?
#   This script trains its own XGBoost, then applies every
#   major interpretation tool to dissect its predictions.
#
# We cover:
#   1. Feature importance (global: which features matter overall?)
#   2. SHAP values (global + local: why did THIS patient get THIS prediction?)
#   3. Partial Dependence Plots (how does changing one feature affect predictions?)
#   4. LIME (local explanation: approximate the model around one patient)
#   5. Calibration curves (are the predicted probabilities trustworthy?)
#   6. Decision curve analysis (is the model useful for clinical decisions?)
#
# This script is SELF-CONTAINED — trains its own XGBoost.
# No dependency on Script 04.
# Target: heart_disease (binary: 0/1)
# ============================================================ #

rm(list = ls())
if (!is.null(dev.list())) dev.off()
gc()

# ---- Packages ----
pacman::p_load(
  dplyr, tidyr, stringr, forcats, tibble, purrr,
  ggplot2, patchwork, scales, viridis,
  caret, pROC,
  xgboost,           # Train the model we'll interpret (also computes SHAP values)
  shapviz,           # Plots for SHAP values (beeswarm, dependence, waterfall)
  pdp,               # Partial dependence / ICE curves
  lime,              # Local Interpretable Model-agnostic Explanations
  here               # here::here() finds the project root (see setwd below)
)

# ---- Working directory ----
# All paths below are relative to the project root (the folder that holds the
# .Rproj file). here::here() finds that folder from wherever you run the script
# (RStudio, VS Code, or the command line), unlike rstudioapi, which only works
# inside RStudio.
setwd(here::here())
dir.create("Outputs/Model_Interpretation", showWarnings = FALSE, recursive = TRUE)
out_dir <- "Outputs/Model_Interpretation"

# ---- Global Plot Theme ----
theme_ml <- theme_minimal(base_size = 13) +
  theme(
    plot.title    = element_text(face = "bold", size = 14),
    plot.subtitle = element_text(color = "grey40", size = 11),
    legend.position = "bottom"
  )

theme_annotation <- theme(
  plot.title    = element_text(face = "bold", size = 14),
  plot.subtitle = element_text(color = "grey40", size = 11)
)

col_neg  <- "#2196F3"
col_pos  <- "#F44336"
col_good <- "#4CAF50"


# ============================================================ #
# SECTION 1: WHY MODEL INTERPRETATION MATTERS
# ============================================================ #
#
# THE PROBLEM:
#   XGBoost tells you "this patient has a 73% chance of heart disease."
#   But a doctor asks: "WHY? Which features drove that prediction?
#   Should I trust this number? Would the prediction change if the
#   patient lost weight?"
#
#   Without interpretation, ML models are BLACK BOXES — accurate
#   but opaque. In healthcare, opaque isn't acceptable.
#
# THE TOOLS (from least to most detailed):
#
#   1. FEATURE IMPORTANCE (Global)
#      "Which features matter most OVERALL?"
#      One bar chart. Quick overview. Doesn't explain individual patients.
#
#   2. PARTIAL DEPENDENCE PLOTS (Global) + ICE curves
#      "How does the model's prediction change as ONE feature varies?"
#      PDP shows the AVERAGE effect; ICE curves show each patient's own
#      line, so you can see individual variation the average hides.
#
#   3. SHAP VALUES (Global + Local)
#      "For EACH patient, how much did EACH feature push the
#       prediction up or down?"
#      The most widely used method. Explains both the model overall AND
#      individual predictions. For tree models (like XGBoost) the exact
#      'TreeSHAP' algorithm is FAST; it is the general model-agnostic
#      versions (KernelSHAP) that are slow.
#
#   4. LIME (Local only)
#      "For THIS ONE patient, what's a simple explanation?"
#      Fits a simple interpretable model (like linear regression)
#      in the neighborhood of one patient. Fast, approximate.
#
#   5. CALIBRATION (Model reliability)
#      "When the model says 30%, does it really mean 30%?"
#      If the model says 10 patients each have 30% risk,
#      roughly 3 of them should actually have heart disease.
#
#   6. DECISION CURVE ANALYSIS (Clinical utility)
#      "Is using this model better than treating everyone or nobody?"
#      Measures net benefit at different decision thresholds.
# ============================================================ #


# ============================================================ #
# SECTION 2: TRAIN AN XGBOOST MODEL (SELF-CONTAINED)
# ============================================================ #

# ---- Load & Prep Data ----
ml_data <- readRDS("Data/ml_teaching_data.rds")

target   <- "heart_disease"
features <- c(
  "age", "sex", "race", "education", "income",
  "smoking_status", "alcohol_use", "physical_activity",
  "bmi", "sbp", "dbp", "cholesterol", "fasting_glucose"
)

ml_data <- ml_data %>%
  dplyr::mutate(
    sex            = factor(sex),
    race           = factor(race),
    education      = factor(education,
                            levels = c("Less than HS", "High School", "Some College",
                                       "Bachelor's", "Graduate")),
    smoking_status = factor(smoking_status,
                            levels = c("Never", "Former", "Current")),
    alcohol_use    = factor(alcohol_use,
                            levels = c("None", "Light", "Moderate", "Heavy"))
  )

# ---- Train/Test Split ----
set.seed(42)
train_index <- caret::createDataPartition(ml_data[[target]], p = 0.75, list = FALSE)
train_df <- ml_data[train_index[, 1], ]
test_df  <- ml_data[-train_index[, 1], ]

# ---- Create XGBoost Matrices ----
xgb_formula  <- as.formula(paste("~", paste(features, collapse = " + ")))
train_matrix <- model.matrix(xgb_formula, data = train_df)[, -1]
test_matrix  <- model.matrix(xgb_formula, data = test_df)[, -1]
train_y      <- as.numeric(train_df[[target]])
test_y       <- as.numeric(test_df[[target]])

dtrain <- xgboost::xgb.DMatrix(data = train_matrix, label = train_y)
dtest  <- xgboost::xgb.DMatrix(data = test_matrix,  label = test_y)

# ---- Train XGBoost ----
xgb_params <- list(
  objective        = "binary:logistic",
  eval_metric      = "auc",
  learning_rate    = 0.05,
  max_depth        = 4,
  subsample        = 0.8,
  colsample_bytree = 0.8,
  min_child_weight = 10,
  min_split_loss   = 1
)

set.seed(42)
xgb_cv <- xgboost::xgb.cv(
  params = xgb_params, data = dtrain, nrounds = 1500,
  nfold = 5, early_stopping_rounds = 50, verbose = 0
)

cv_log     <- as.data.frame(xgb_cv$evaluation_log)
cv_auc_col <- grep("test.*auc.*mean", colnames(cv_log), value = TRUE)[1]
if (is.na(cv_auc_col)) cv_auc_col <- grep("test.*auc", colnames(cv_log), value = TRUE)[1]
best_iter  <- which.max(cv_log[[cv_auc_col]])

set.seed(42)
xgb_model <- xgboost::xgb.train(
  params = xgb_params, data = dtrain, nrounds = best_iter, verbose = 0
)

test_probs <- predict(xgb_model, newdata = dtest)
roc_obj    <- pROC::roc(test_y, test_probs, quiet = TRUE)
auc_val    <- round(as.numeric(pROC::auc(roc_obj)), 4)

cat("XGBoost trained:", best_iter, "rounds | Test AUC:", auc_val, "\n")
cat("Now we dissect this model.\n\n")


# ============================================================ #
# SECTION 3: FEATURE IMPORTANCE (GLOBAL)
# ============================================================ #
#
# XGBoost tracks three importance metrics:
#   Gain: average improvement in prediction accuracy when a feature is used
#   Cover: average number of patients affected by splits on this feature
#   Frequency: how often the feature is used in splits across all trees
#
# GAIN is usually the most informative — it measures how much each
# feature actually improves predictions when the model uses it.
# CAUTION: these built-in scores describe how the model was BUILT (on training
# data), and they favour features with many distinct values (continuous ones
# get more chances to split). Section 3b adds PERMUTATION importance, which
# instead measures how much the model's accuracy on HELD-OUT data drops when a
# feature is scrambled — a more honest "does the model really need this?" test.

# ---- 3a: XGBoost Built-in Importance ----
imp_matrix <- xgboost::xgb.importance(model = xgb_model)

# Map dummy names back to parent features
imp_matrix$parent <- dplyr::case_when(
  stringr::str_detect(imp_matrix$Feature, "^sex")             ~ "sex",
  stringr::str_detect(imp_matrix$Feature, "^race")            ~ "race",
  stringr::str_detect(imp_matrix$Feature, "^education")       ~ "education",
  stringr::str_detect(imp_matrix$Feature, "^smoking_status")  ~ "smoking_status",
  stringr::str_detect(imp_matrix$Feature, "^alcohol_use")     ~ "alcohol_use",
  TRUE ~ imp_matrix$Feature
)

parent_imp <- imp_matrix %>%
  dplyr::group_by(parent) %>%
  dplyr::summarise(Gain = sum(Gain), .groups = "drop") %>%
  dplyr::arrange(dplyr::desc(Gain)) %>%
  dplyr::mutate(parent = forcats::fct_inorder(parent))

p_imp <- ggplot(parent_imp, aes(x = Gain, y = forcats::fct_rev(parent))) +
  geom_col(fill = "#1565C0", width = 0.7) +
  geom_text(aes(label = round(Gain, 3)), hjust = -0.1, size = 3.5) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(
    title    = "XGBoost Feature Importance (Gain)",
    subtitle = "Gain = how much each feature improves predictions when used in a split.\nHigher = the model relies more on this feature. Quick global overview.",
    x = "Total Gain", y = NULL
  ) +
  theme_ml

print(p_imp)
ggsave(file.path(out_dir, "01_feature_importance.png"), p_imp,
       width = 10, height = 7, dpi = 150, bg = "white")


# ---- 3b: Permutation Importance (on the TEST set) ----
# Idea: scramble ONE feature across test patients (breaking its link to the
# outcome) and see how much the test AUC falls. A big drop = the model truly
# relies on that feature. Dummy columns belonging to one factor (e.g. all the
# smoking_status columns) are scrambled TOGETHER, using the same shuffled
# row order, so the dummies stay consistent with each other.
perm_importance <- function(model, X, y, feature_names, n_repeats = 5) {
  base_auc <- as.numeric(pROC::auc(pROC::roc(y, predict(model, X), quiet = TRUE)))
  purrr::map_dfr(feature_names, function(f) {
    cols <- which(startsWith(colnames(X), f))   # all columns that belong to feature f
    drops <- replicate(n_repeats, {
      Xp <- X
      shuffled <- sample(nrow(X))                # one shuffle shared by all of f's columns
      Xp[, cols] <- X[shuffled, cols]
      base_auc - as.numeric(pROC::auc(pROC::roc(y, predict(model, Xp), quiet = TRUE)))
    })
    tibble(feature = f, auc_drop = mean(drops), sd = sd(drops))
  }) %>% dplyr::arrange(dplyr::desc(auc_drop))
}

set.seed(42)
perm_imp <- perm_importance(xgb_model, test_matrix, test_y, features)
cat("\nPermutation importance (AUC drop on test set when feature is scrambled):\n")
print(as.data.frame(perm_imp))

p_perm <- ggplot(perm_imp, aes(x = auc_drop, y = forcats::fct_reorder(feature, auc_drop))) +
  geom_col(fill = "#00897B", width = 0.7) +
  geom_errorbar(aes(xmin = auc_drop - sd, xmax = auc_drop + sd),
                orientation = "y", width = 0.3, color = "grey30") +
  labs(
    title    = "Permutation Importance (Test Set)",
    subtitle = "How much does test AUC fall when one feature is scrambled?\nBars near 0 = the model barely needs that feature. Whiskers = +/- 1 SD over repeats.",
    x = "Drop in AUC", y = NULL
  ) +
  theme_ml

print(p_perm)
ggsave(file.path(out_dir, "01b_permutation_importance.png"), p_perm,
       width = 10, height = 7, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 4: SHAP VALUES
# ============================================================ #
#
# WHAT ARE SHAP VALUES?
#   For each patient and each feature, the SHAP value tells you:
#   "How much did THIS feature push THIS patient's prediction
#    away from the average prediction?"
#
#   IMPORTANT — THE UNITS: for a binary:logistic XGBoost model, SHAP values
#   are in LOG-ODDS units (the scale the trees add up on before the final
#   probability is computed), NOT in probability. A SHAP value of +0.15 does
#   NOT mean "+15 percentage points"; it means "+0.15 on the log-odds scale".
#   The conversion to probability is non-linear (probability = 1/(1+exp(-x))),
#   so the same SHAP value moves a 2% risk by a little and a 50% risk by more.
#
#   Example (log-odds): baseline = -2.8 (about a 6% heart disease rate).
#   For patient #42:
#     age SHAP = +1.2 → being 78 pushed the log-odds UP by 1.2
#     smoking SHAP = +0.4 → being a current smoker pushed it UP
#     income SHAP = -0.1 → high income pushed it DOWN slightly
#     baseline + all SHAP values = final log-odds = -2.8+1.2+0.4-0.1+... 
#     Then convert once at the end: probability = plogis(final log-odds).
#   (We verify this arithmetic on real patients in Section 4a.)
#
# WHY SHAP IS SO POPULAR:
#   - Explains BOTH global patterns and individual predictions
#   - Mathematically grounded (Shapley values from game theory)
#   - Additive: SHAP values sum to the prediction (on the log-odds scale)
#   - Consistent: if a feature contributes more, its SHAP is larger
#   - For tree models, TreeSHAP computes exact values QUICKLY (seconds for
#     thousands of patients). Only model-agnostic SHAP (KernelSHAP) is slow.
#
# WHAT SHAP IS NOT (read this before showing anyone a SHAP plot):
#   - NOT causal. SHAP describes how the MODEL uses features, not what would
#     happen to a real patient if you changed a feature. "Smoking raised this
#     patient's score" does not mean quitting would lower their actual risk.
#   - Correlated features share credit. If age and blood pressure move
#     together, the model may lean on either; SHAP splits the credit between
#     them in a way that depends on the model, so one feature's SHAP can look
#     small just because a correlated feature absorbed its signal.
#
# TWO VIEWS:
#   Summary plot: shows distribution of SHAP values across ALL patients
#   Waterfall plot: explains ONE patient's prediction step by step

# ---- 4a: Compute SHAP Values ----
# XGBoost has TreeSHAP built in: predict(..., predcontrib = TRUE) returns one
# column of SHAP values per feature, plus a final baseline column ("(Intercept)" in xgboost 3.x, "BIAS" before)
# (the model's average output, in log-odds). We use 2,000 test patients; this
# runs in about a second because TreeSHAP is fast for tree models.
set.seed(42)
shap_sample_idx <- sample(1:nrow(test_matrix), min(2000, nrow(test_matrix)))
X_shap <- test_matrix[shap_sample_idx, , drop = FALSE]

shap_contrib <- predict(xgb_model, X_shap, predcontrib = TRUE)
baseline_col <- intersect(c("(Intercept)", "BIAS"), colnames(shap_contrib))[1]  # name differs by xgboost version
baseline_val <- shap_contrib[1, baseline_col]                      # baseline, log-odds
shap_matrix  <- shap_contrib[, colnames(shap_contrib) != baseline_col, drop = FALSE]

# SANITY CHECK of additivity: baseline + sum of a patient's SHAP values should
# equal the model's raw (log-odds) output, and plogis() of that should equal the
# predicted probability. If this prints a tiny number, the explanation is exact.
raw_margin  <- predict(xgb_model, X_shap, outputmargin = TRUE)
shap_total  <- baseline_val + rowSums(shap_matrix)
cat("SHAP values computed for", length(shap_sample_idx), "patients\n")
cat("Baseline (log-odds):", round(baseline_val, 3),
    "= baseline probability", round(plogis(baseline_val) * 100, 1), "%\n")
cat("Max |baseline + sum(SHAP) - model log-odds| =",
    signif(max(abs(shap_total - raw_margin)), 3), "(should be ~0)\n")

# shapviz bundles SHAP values + the feature values so its plot functions can
# colour dots by feature value. (S = SHAP matrix, X = features, baseline.)
sv <- shapviz::shapviz(shap_matrix, X = as.data.frame(X_shap), baseline = baseline_val)


# ---- 4b: SHAP Summary Plot (Beeswarm) ----
# Each dot = one patient x one feature.
# X-axis = SHAP value in LOG-ODDS (how much it pushed the prediction).
# Color = feature value (red = high, blue = low).
# Features sorted by total importance (top = most important).
p_shap_summary <- shapviz::sv_importance(sv, kind = "beeswarm", max_display = 15) +
  labs(
    title    = "SHAP Summary Plot — How Each Feature Affects Predictions",
    subtitle = "Each dot = one patient. X-axis = SHAP value in LOG-ODDS (positive = raises predicted risk).\nColor = feature value (high = yellow/red, low = blue/purple, per the legend).\nRead the colours: do high values of a feature push dots right or left?",
    x = "SHAP value (log-odds)"
  ) +
  theme_ml +
  theme(plot.title = element_text(face = "bold", size = 14))

print(p_shap_summary)
ggsave(file.path(out_dir, "02_shap_summary.png"), p_shap_summary,
       width = 10, height = 8, dpi = 150, bg = "white")


# ---- 4c: SHAP Dependence Plots ----
# How does the SHAP value for one feature change across its range?
# Shows nonlinear effects and interactions.

# Age dependence
p_shap_age <- shapviz::sv_dependence(sv, v = "age", color_var = NULL,
                                     alpha = 0.3, size = 1) +
  geom_smooth(method = "loess", formula = y ~ x, se = FALSE, color = "#E53935") +
  labs(
    title    = "SHAP Dependence — Age",
    subtitle = "Each dot = one patient. Y-axis = how much age pushed their log-odds.\nA curve that bends upward means risk accelerates with age (nonlinear effect).",
    y = "SHAP value for age (log-odds)"
  ) +
  theme_ml

ggsave(file.path(out_dir, "03_shap_dependence_age.png"), p_shap_age,
       width = 10, height = 7, dpi = 150, bg = "white")

# Cholesterol dependence (colored by age to show interaction)
# Using a continuous feature avoids the dummy-coding name issue that
# occurs with ordered factors (model.matrix creates .L, .Q, .C columns
# instead of intuitive names like "smoking_statusCurrent").
p_shap_chol <- shapviz::sv_dependence(sv, v = "cholesterol", color_var = "age",
                                      alpha = 0.3, size = 1) +
  geom_smooth(aes(x = .data[["cholesterol"]], y = .data[["shap"]]),
              inherit.aes = FALSE, method = "loess", formula = y ~ x,
              se = FALSE, color = "#E53935") +
  labs(
    title    = "SHAP Dependence — Cholesterol (Colored by Age)",
    subtitle = "Each dot = one patient. Y-axis = how much cholesterol pushed their log-odds.\nColor = age. If, at the same cholesterol, older patients sit higher or lower than\nyounger ones, there may be an age x cholesterol interaction.",
    y = "SHAP value for cholesterol (log-odds)"
  ) +
  theme_ml

ggsave(file.path(out_dir, "04_shap_dependence_cholesterol.png"), p_shap_chol,
       width = 10, height = 7, dpi = 150, bg = "white")


# ---- 4d: SHAP Waterfall for Individual Patients ----
# Explain specific predictions: a high-risk and a low-risk patient
# Find a high-risk and low-risk patient from the SHAP sample
sample_probs <- test_probs[shap_sample_idx]
high_risk_idx <- which.max(sample_probs)
low_risk_idx  <- which.min(sample_probs)

# Build waterfall data manually (more reliable than package functions)
build_waterfall <- function(shap_values, feature_names, patient_idx, baseline) {
  vals <- as.numeric(shap_values[patient_idx, ])
  df <- tibble(feature = feature_names, shap = vals) %>%
    dplyr::arrange(dplyr::desc(abs(shap))) %>%
    dplyr::slice_head(n = 10)  # Top 10 features
  df$feature <- forcats::fct_inorder(df$feature)
  df$direction <- ifelse(df$shap > 0, "Increases risk", "Decreases risk")
  return(df)
}

feat_names <- colnames(shap_matrix)

wf_high <- build_waterfall(shap_matrix, feat_names, high_risk_idx, baseline_val)
wf_low  <- build_waterfall(shap_matrix, feat_names, low_risk_idx, baseline_val)

# NOTE on the bars: each bar is a SHAP value in LOG-ODDS. The bars (all
# features, not just the top 10 shown) plus the baseline add up to the patient's
# log-odds; plogis() of that total is the predicted probability in the title.
p_wf_high <- ggplot(wf_high, aes(x = shap, y = forcats::fct_rev(feature), fill = direction)) +
  geom_col(width = 0.7) +
  geom_vline(xintercept = 0, color = "grey40") +
  scale_fill_manual(values = c("Increases risk" = col_pos, "Decreases risk" = col_neg)) +
  labs(
    title    = paste0("SHAP Waterfall — High-Risk Patient (Predicted: ",
                      round(sample_probs[high_risk_idx] * 100, 1), "%)"),
    subtitle = "Each bar = how much one feature pushed this patient's LOG-ODDS (not percentage points).\nRed = increased risk. Blue = decreased risk.",
    x = "SHAP Value (log-odds)", y = NULL, fill = NULL
  ) +
  theme_ml

p_wf_low <- ggplot(wf_low, aes(x = shap, y = forcats::fct_rev(feature), fill = direction)) +
  geom_col(width = 0.7) +
  geom_vline(xintercept = 0, color = "grey40") +
  scale_fill_manual(values = c("Increases risk" = col_pos, "Decreases risk" = col_neg)) +
  labs(
    title    = paste0("SHAP Waterfall — Low-Risk Patient (Predicted: ",
                      round(sample_probs[low_risk_idx] * 100, 1), "%)"),
    subtitle = "Same visualization for a low-risk patient, again in log-odds.\nBlue bars push the prediction below the baseline.",
    x = "SHAP Value (log-odds)", y = NULL, fill = NULL
  ) +
  theme_ml

p_waterfall <- p_wf_high / p_wf_low +
  patchwork::plot_annotation(
    title = "Individual Patient Explanations — SHAP Waterfall",
    theme = theme_annotation
  )

print(p_waterfall)
ggsave(file.path(out_dir, "05_shap_waterfall.png"), p_waterfall,
       width = 11, height = 12, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 5: PARTIAL DEPENDENCE PLOTS (PDP) AND ICE CURVES
# ============================================================ #
#
# WHAT IS A PDP?
#   "If I change ONE feature for EVERY patient while holding
#    all other features constant, how does the average prediction change?"
#
# HOW IT WORKS:
#   1. Pick a feature (e.g., age)
#   2. For each value of age (20, 25, 30, ...):
#      a. Set ALL patients' age to that value
#      b. Predict for all patients
#      c. Record the AVERAGE prediction
#   3. Plot average prediction vs feature value
#
# This shows the MARGINAL EFFECT of each feature — averaging out
# the effects of all other features. It's the "all else equal" view.
#
# LIMITATION: PDPs can be misleading if features are correlated.
# Example: setting age=25 AND cholesterol=280 might never happen
# in real data, but PDP considers it anyway.
#
# A FLAT PDP DOES NOT MEAN "THIS FEATURE IS IRRELEVANT". The PDP is an
# AVERAGE over patients. If the feature raises risk for half the patients and
# lowers it for the other half (because it interacts with another feature), the
# two effects cancel in the average and the line looks flat even though the
# model uses the feature heavily. The cure is ICE curves (Individual
# Conditional Expectation): one thin line PER PATIENT, drawn with the same
# set-the-feature-and-predict recipe. The PDP is simply the average of the ICE
# lines. If the thin lines fan out or cross, the average is hiding something.

# ---- 5a: ICE curves + PDP for Top Features ----
# SPEED: a PDP needs (grid points) x (patients) predictions per feature. We use
# a random subsample of 1,000 training patients instead of all ~19,000; the
# averages are almost identical and it runs many times faster.
# The prediction wrapper must return ONE predicted probability PER PATIENT.
predict_xgb_prob <- function(object, newdata) {
  predict(object, as.matrix(newdata))
}

set.seed(42)
pdp_train <- as.data.frame(train_matrix[sample(nrow(train_matrix), 1000), ])
ice_ids   <- sample(nrow(pdp_train), 150)        # draw only 150 thin ICE lines

# Helper (defined here so the script stays self-contained): compute ICE curves
# for one feature with pdp::partial(ice = TRUE), then plot thin grey patient
# lines plus a thick coloured line = the PDP (their average).
make_ice_plot <- function(feature, label, color) {
  ice <- pdp::partial(
    xgb_model, pred.var = feature, train = pdp_train,
    pred.fun = predict_xgb_prob, ice = TRUE, grid.resolution = 25,
    progress = "none"
  )
  ice <- as.data.frame(ice)
  pd  <- ice %>%
    dplyr::group_by(.data[[feature]]) %>%
    dplyr::summarise(yhat = mean(yhat), .groups = "drop")   # the PDP = average of ICE
  ice_thin <- ice %>% dplyr::filter(yhat.id %in% ice_ids)

  ggplot() +
    geom_line(data = ice_thin, aes(x = .data[[feature]], y = yhat, group = yhat.id),
              color = "grey70", alpha = 0.4, linewidth = 0.3) +
    geom_line(data = pd, aes(x = .data[[feature]], y = yhat),
              color = color, linewidth = 1.5) +
    geom_rug(data = tibble(v = train_matrix[, feature]),
             aes(x = v), inherit.aes = FALSE, alpha = 0.05, sides = "b") +
    labs(
      title    = paste("ICE + Partial Dependence —", label),
      subtitle = "Thin grey = individual patients (ICE). Thick line = their average (PDP).\nParallel thin lines = a uniform effect. Fanning or crossing lines = the\neffect differs by patient (interaction) and the average alone would hide it.",
      x = label, y = "Predicted P(Heart Disease)"
    ) +
    theme_ml
}

p_pdp_age <- make_ice_plot("age", "Age", "#1565C0")
p_pdp_bmi <- make_ice_plot("bmi", "BMI", "#E53935")
p_pdp_sbp <- make_ice_plot("sbp", "Systolic BP", "#43A047")

p_pdp_grid <- p_pdp_age | p_pdp_bmi | p_pdp_sbp
p_pdp_grid <- p_pdp_grid + patchwork::plot_annotation(
  title = "Partial Dependence + ICE — Top Features",
  subtitle = "A flat thick line does NOT prove a feature is irrelevant: opposite individual effects can cancel in the average.",
  theme = theme_annotation
)

print(p_pdp_grid)
ggsave(file.path(out_dir, "06_partial_dependence.png"), p_pdp_grid,
       width = 15, height = 6, dpi = 150, bg = "white")


# ---- 5b: 2D PDP — Age × SBP Interaction ----
# Without ice = TRUE, pdp wants the prediction function to return ONE number
# (the average over all patients for that grid cell), so we wrap ours in mean().
predict_xgb_mean <- function(object, newdata) mean(predict_xgb_prob(object, newdata))
pdp_2d <- pdp::partial(
  xgb_model,
  pred.var  = c("age", "sbp"),
  train     = pdp_train,          # the 1,000-patient subsample keeps this fast
  pred.fun  = predict_xgb_mean,
  grid.resolution = 25,
  progress  = "none"
)

p_pdp_2d <- ggplot(pdp_2d, aes(x = age, y = sbp, fill = yhat)) +
  geom_tile() +
  scale_fill_gradient2(low = col_neg, mid = "white", high = col_pos,
                       midpoint = mean(pdp_2d$yhat), name = "P(Heart\nDisease)") +
  labs(
    title    = "2D Partial Dependence — Age × SBP",
    subtitle = "Shows how the prediction changes across COMBINATIONS of age and SBP.\nRed = higher predicted risk. Blue = lower risk.\nNon-parallel contours would indicate an interaction effect.",
    x = "Age", y = "Systolic Blood Pressure"
  ) +
  theme_ml +
  theme(panel.grid = element_blank())

print(p_pdp_2d)
ggsave(file.path(out_dir, "07_pdp_2d_age_sbp.png"), p_pdp_2d,
       width = 10, height = 8, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 6: LIME — LOCAL INTERPRETABLE EXPLANATIONS
# ============================================================ #
#
# WHAT IS LIME?
#   "Fit a simple model that explains ONE prediction."
#
# HOW IT WORKS:
#   1. Pick one patient you want to explain
#   2. Generate many SIMILAR patients (perturbed versions)
#   3. Get the black box's prediction for each perturbed patient
#   4. Fit a simple model (like linear regression) to those
#      predictions, weighted by similarity to the original patient
#   5. The simple model's coefficients explain the prediction
#
# LIME vs SHAP:
#   - LIME: approximate, explains one patient at a time, and its random
#     perturbations mean the explanation can change a little between runs
#     (we fix the seed so ours is reproducible)
#   - SHAP: exact (for tree models), can explain all patients at once
#   - LIME works with ANY model that outputs predictions, which matters when no
#     fast exact SHAP method exists for that model type
#   - In practice, SHAP has largely replaced LIME for tree models
#
# We include LIME because it's conceptually important and widely cited.

# ---- 6a: Set Up LIME Explainer ----
# LIME needs to know (1) what KIND of model it is explaining, and (2) how to ask
# the model for predictions. We tell it with two small functions attached to a
# thin "wrapper" around our XGBoost model. The prediction function returns one
# column of probabilities per class (No / Yes), which is what lime expects for a
# classification model.
xgb_lime_model <- structure(list(booster = xgb_model), class = "xgb_prob_wrapper")

model_type.xgb_prob_wrapper <- function(x, ...) "classification"

predict_model.xgb_prob_wrapper <- function(x, newdata, type, ...) {
  probs <- predict(x$booster, as.matrix(newdata))
  data.frame(No = 1 - probs, Yes = probs, check.names = FALSE)
}

# LIME also needs the training data as a regular data frame, to learn what
# typical values (and bins) of each feature look like.
train_df_for_lime <- as.data.frame(train_matrix)

lime_explainer <- lime::lime(
  x     = train_df_for_lime,
  model = xgb_lime_model,
  bin_continuous = TRUE,
  n_bins = 5
)

# ---- 6b: Explain Two Patients ----
# High-risk and low-risk from the test set
test_df_for_lime <- as.data.frame(test_matrix)
test_probs_all   <- predict(xgb_model, newdata = dtest)

high_risk_test <- which.max(test_probs_all)
low_risk_test  <- which.min(test_probs_all)

set.seed(42)   # LIME perturbs patients at random; fix the seed for repeatable output
lime_explanations <- lime::explain(
  x         = test_df_for_lime[c(high_risk_test, low_risk_test), ],
  explainer = lime_explainer,
  n_labels  = 1,
  n_features = 8,
  feature_select = "highest_weights"
)

p_lime <- lime::plot_explanations(lime_explanations) +
  labs(
    title    = "LIME Explanations — High-Risk vs Low-Risk Patient",
    subtitle = "LIME fits a simple model around each patient to explain the prediction.\nGreen = supports the predicted class. Red = contradicts it."
  ) +
  theme_ml +
  theme(axis.text.y = element_text(size = 9))

print(p_lime)
ggsave(file.path(out_dir, "08_lime_explanations.png"), p_lime,
       width = 12, height = 8, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 7: CALIBRATION CURVE
# ============================================================ #
#
# WHAT IS CALIBRATION?
#   "When the model says 30% risk, do 30% of those patients
#    actually have heart disease?"
#
# A model can have high AUC (good at RANKING patients) but
# poor calibration (the actual probabilities are wrong).
# Example: a model might rank patients correctly but predict
# 50% when the true risk is only 10%.
#
# HOW TO CHECK:
#   1. Bin patients by predicted probability (0-10%, 10-20%, etc.)
#   2. In each bin, compute the actual % with heart disease
#   3. Plot predicted % vs actual %
#   Perfect calibration = points on the diagonal.
#   Above diagonal = model UNDERESTIMATES risk.
#   Below diagonal = model OVERESTIMATES risk.

# ---- 7a: Build Calibration Curve ----
cal_df <- tibble(
  predicted = test_probs,
  actual    = test_y
)

# Create probability bins
n_bins <- 10
cal_df$bin <- cut(cal_df$predicted,
                  breaks = seq(0, 1, length.out = n_bins + 1),
                  include.lowest = TRUE)

cal_summary <- cal_df %>%
  dplyr::group_by(bin) %>%
  dplyr::summarise(
    mean_predicted = mean(predicted),
    mean_actual    = mean(actual),
    n              = dplyr::n(),
    .groups = "drop"
  )

p_cal <- ggplot(cal_summary, aes(x = mean_predicted, y = mean_actual)) +
  geom_abline(linetype = "dashed", color = "grey50") +
  geom_point(aes(size = n), color = "#1565C0") +
  geom_line(color = "#1565C0", linewidth = 0.8) +
  scale_size_continuous(range = c(2, 8), name = "Patients\nin bin") +
  coord_equal(xlim = c(0, max(cal_summary$mean_predicted) * 1.1),
              ylim = c(0, max(cal_summary$mean_actual) * 1.1)) +
  labs(
    title    = "Calibration Curve — Are Predicted Probabilities Trustworthy?",
    subtitle = "Perfect calibration = points on the dashed diagonal.\nAbove diagonal = model underestimates risk. Below = overestimates.\nLarger dots = more patients in that bin.",
    x = "Mean Predicted Probability",
    y = "Observed Proportion (Actual)"
  ) +
  theme_ml

print(p_cal)
ggsave(file.path(out_dir, "09_calibration_curve.png"), p_cal,
       width = 9, height = 8, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 8: DECISION CURVE ANALYSIS (DCA)
# ============================================================ #
#
# WHAT IS DCA?
#   "Is using this model to make clinical decisions better than
#    the alternatives (treat everyone, treat nobody)?"
#
# THE CONCEPT — THRESHOLD PROBABILITY:
#   A doctor has a threshold: "I'll treat if the risk is above X%."
#   Different thresholds reflect different risk tolerances.
#     Aggressive doctor: treat if risk > 5% (low threshold)
#     Conservative doctor: treat if risk > 20% (high threshold)
#
# NET BENEFIT:
#   At each threshold, DCA computes:
#     Net benefit = (true positives / N) - (false positives / N) × (threshold / (1-threshold))
#   The second term penalizes false positives — the penalty increases
#   as the threshold increases (conservative doctors penalize FP more).
#
# THE PLOT:
#   X-axis = threshold probability
#   Y-axis = net benefit
#   Three lines: Model, Treat All, Treat None (always 0)
#   The model is useful where its curve is ABOVE both alternatives.

# ---- 8a: Compute DCA ----
thresholds <- seq(0.01, 0.50, by = 0.01)

dca_df <- purrr::map_dfr(thresholds, function(pt) {
  # Model predictions at this threshold
  pred_positive <- test_probs >= pt
  tp <- sum(pred_positive & test_y == 1)
  fp <- sum(pred_positive & test_y == 0)
  n  <- length(test_y)
  
  # Net benefit for model
  nb_model <- (tp / n) - (fp / n) * (pt / (1 - pt))
  
  # Net benefit for "treat all"
  prevalence <- mean(test_y)
  nb_all <- prevalence - (1 - prevalence) * (pt / (1 - pt))
  
  tibble(threshold = pt, model = nb_model, treat_all = nb_all, treat_none = 0)
})

dca_long <- dca_df %>%
  tidyr::pivot_longer(-threshold, names_to = "strategy", values_to = "net_benefit") %>%
  dplyr::mutate(strategy = dplyr::case_when(
    strategy == "model"      ~ "XGBoost Model",
    strategy == "treat_all"  ~ "Treat All",
    strategy == "treat_none" ~ "Treat None"
  ))

p_dca <- ggplot(dca_long, aes(x = threshold, y = net_benefit, color = strategy)) +
  geom_line(linewidth = 1) +
  scale_color_manual(values = c(
    "XGBoost Model" = "#1565C0", "Treat All" = "#FF9800", "Treat None" = "grey50"
  )) +
  coord_cartesian(ylim = c(-0.05, max(dca_df$model) * 1.2)) +
  labs(
    title    = "Decision Curve Analysis — Is the Model Clinically Useful?",
    subtitle = "The model is useful where its curve (blue) is ABOVE both alternatives.\nX-axis = how aggressive the clinician is (low threshold = aggressive).\nY-axis = net benefit (higher is better).",
    x = "Threshold Probability",
    y = "Net Benefit",
    color = "Strategy"
  ) +
  theme_ml

print(p_dca)
ggsave(file.path(out_dir, "10_decision_curve.png"), p_dca,
       width = 11, height = 7, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 9: SAVE RESULTS
# ============================================================ #

results_interp <- list(
  xgb_model      = xgb_model,
  auc            = auc_val,
  feature_imp    = parent_imp,
  calibration    = cal_summary,
  permutation_imp = perm_imp,
  best_iter      = best_iter
)

saveRDS(results_interp, file.path(out_dir, "results_interpretation.rds"))
cat("\nResults saved to:", out_dir, "\n")


# ============================================================ #
# SECTION 10: SUMMARY & WHAT WE LEARNED
# ============================================================ #

cat("\n")
cat("=== MODEL INTERPRETATION — SUMMARY ===\n")
cat("XGBoost AUC:", auc_val, "| Best iteration:", best_iter, "\n")

cat("\nWHAT WE LEARNED:\n")
cat("1.  FEATURE IMPORTANCE gives a quick global ranking of which\n")
cat("    features the model uses most. But it doesn't explain HOW\n")
cat("    or tell you about individual patients.\n")
cat("2.  SHAP VALUES are the most widely used interpretation method.\n")
cat("    They explain EACH prediction by showing how much EACH feature\n")
cat("    pushed it up or down. They're additive: baseline + all SHAP values =\n")
cat("    the model's LOG-ODDS (not probability!). TreeSHAP is fast for trees.\n")
cat("    SHAP is NOT causal, and correlated features share credit.\n")
cat("3.  The SHAP SUMMARY PLOT shows global patterns: which features matter\n")
cat("    and in what direction (read the colours: do high values push right?).\n")
cat("4.  SHAP DEPENDENCE PLOTS reveal nonlinear effects and possible\n")
cat("    interactions — look at the curve shape and the colour pattern.\n")
cat("5.  SHAP WATERFALLS explain individual patients: bars are log-odds\n")
cat("    contributions that, with the baseline, sum to the log-odds; then\n")
cat("    plogis() converts the total to the predicted probability.\n")
cat("6.  PARTIAL DEPENDENCE shows the AVERAGE effect of changing one feature.\n")
cat("    A flat line does NOT prove irrelevance: ICE curves (one line per\n")
cat("    patient) show effects that cancel out in the average.\n")
cat("    PERMUTATION IMPORTANCE (Section 3b) checks which features the model\n")
cat("    really needs on held-out data.\n")
cat("7.  LIME fits a simple model around one patient for a local explanation.\n")
cat("    Model-agnostic, but approximate and a little random.\n")
cat("8.  CALIBRATION checks if predicted probabilities are trustworthy.\n")
cat("    High AUC ≠ good calibration. A model can rank well but give\n")
cat("    wrong absolute probabilities.\n")
cat("9.  DECISION CURVE ANALYSIS asks: 'Is using this model better than\n")
cat("    treating everyone or nobody?' It measures clinical utility, not\n")
cat("    just statistical performance.\n")
cat("10. No single interpretation tool is enough. Use them together:\n")
cat("    Feature importance → Permutation → SHAP → PDP/ICE → Calibration → DCA.\n")
cat("    And remember: all of them explain the MODEL, not cause and effect.\n")

cat("\nWHEN TO USE EACH TOOL:\n")
cat("  Feature importance: Quick first look, presentations\n")
cat("  SHAP summary:       Detailed global patterns, publications\n")
cat("  SHAP waterfall:     Explaining specific patients to clinicians\n")
cat("  PDP + ICE:          'What if?' averages, plus per-patient variation\n")
cat("  Permutation imp.:   Honest held-out check of what the model needs\n")
cat("  LIME:               Model-agnostic local explanation when no fast SHAP exists\n")
cat("  Calibration:        Before deploying any model in practice\n")
cat("  DCA:                Justifying clinical use of the model\n")
cat("===================================\n")

cat("\nScript 11 complete.\n")