# ============================================================ #
# 05 — k-Nearest Neighbours (KNN) and Support Vector Machines (SVM)
# ============================================================ #
# Purpose: Teach two "geometry-based" classifiers that predict by
#          measuring DISTANCES between patients.
#          Covers: why distance-based models need scaled features,
#          KNN and the choice of k (bias-variance tradeoff),
#          SVM margins, linear vs RBF kernels, tuning cost/gamma,
#          class imbalance (~6% prevalence), and honest evaluation
#          (ROC/AUC, a threshold chosen WITHOUT peeking at the test set).
# Target:  heart_disease (binary: 0/1)
# ============================================================ #

rm(list = ls())
if (!is.null(dev.list())) dev.off()
gc()

# ---- Packages ----
pacman::p_load(
  dplyr, tidyr, ggplot2, patchwork, pROC, caret,
  e1071,          # svm(): the classic SVM implementation (wraps LIBSVM, written in C++)
  scales, forcats, tibble, here
)

# ---- Working directory ----
# All paths below are relative to the project root (the folder that holds the
# .Rproj file). here::here() finds that folder from wherever you run the script
# (RStudio, VS Code, or the command line), unlike rstudioapi, which only works
# inside RStudio.
setwd(here::here())
dir.create("Outputs/KNN_SVM", showWarnings = FALSE, recursive = TRUE)
out_dir <- "Outputs/KNN_SVM"

# ---- Global Plot Theme ----
theme_ml <- theme_minimal(base_size = 13) +
  theme(
    plot.title    = element_text(face = "bold", size = 14),
    plot.subtitle = element_text(color = "grey40", size = 11),
    legend.position = "bottom"
  )

# For patchwork plot_annotation() — must be a raw theme() object
theme_annotation <- theme(
  plot.title    = element_text(face = "bold", size = 14),
  plot.subtitle = element_text(color = "grey40", size = 11)
)

# Color palette — consistent across all scripts
col_neg  <- "#2196F3"   # Blue  = no disease
col_pos  <- "#F44336"   # Red   = disease
col_good <- "#4CAF50"   # Green = correct

# ---- Load Data ----
ml_data <- readRDS("Data/ml_teaching_data.rds")

target   <- "heart_disease"
features <- c(
  "age", "sex", "race", "education", "income",
  "smoking_status", "alcohol_use", "physical_activity",
  "bmi", "sbp", "dbp", "cholesterol", "fasting_glucose"
)

cat("Dataset:", nrow(ml_data), "rows |", ncol(ml_data), "columns\n")
cat("Heart disease prevalence:", round(mean(ml_data[[target]]) * 100, 1), "%\n")


# ============================================================ #
# SECTION 1: WHAT ARE KNN AND SVM?
# ============================================================ #
#
# Both models treat each patient as a POINT in space. Age, BMI,
# blood pressure... each feature is one axis (we have ~25 axes
# once categories are turned into 0/1 columns). Patients who are
# alike sit close together; patients who differ sit far apart.
#
# ---- k-NEAREST NEIGHBOURS (KNN) ----
# ANALOGY: You move to a new town and want to know whether a
# neighbourhood is safe. You ask the k houses closest to yours.
# If most of them say "yes", you go with "yes".
#
#   To predict a NEW patient:
#     1. Measure the distance from the new patient to every
#        training patient.
#     2. Pick the k closest ones (the "neighbours").
#     3. Predicted probability of disease = the fraction of those
#        k neighbours who had disease.
#
# KNN has NO training step. It just memorises the training data
# ("lazy learner") and does all the work at prediction time. That
# makes prediction slow on big data: every new patient must be
# compared with every training patient.
#
# ---- SUPPORT VECTOR MACHINE (SVM) ----
# ANALOGY: Two groups of people stand in a field. You must lay down
# a rope that separates them. Many ropes work, but the BEST rope
# is the one with the widest empty strip ("margin") on each side,
# so that new people who wander in are still classified safely.
# The few people standing right at the edge of the strip are the
# "support vectors" — they alone decide where the rope goes.
#
#   - LINEAR SVM: the rope is straight (a flat plane in many dims).
#   - RBF-KERNEL SVM: the "kernel trick" lets the rope curve and
#     wiggle, by measuring similarity between patients with a
#     bell-shaped (Gaussian) function of their distance.
#
# SVM's two main knobs:
#   cost  (C)   = how much we punish patients on the wrong side of
#                 the strip. High C = rigid, fits training data
#                 closely (risk of overfitting). Low C = relaxed,
#                 smoother (risk of underfitting).
#   gamma (RBF) = how far one patient's influence reaches. High
#                 gamma = tiny islands around each point (wiggly,
#                 overfit). Low gamma = broad smooth regions.
#
# HOW THEY DIFFER FROM OTHER MODELS:
#   - Logistic regression: one straight boundary, fast, explainable.
#     A linear SVM is its cousin (it uses a different loss function).
#   - Trees / Random Forest / XGBoost: split on one feature at a
#     time, so they do NOT care about feature scale. KNN and SVM
#     use distances across ALL features, so scale matters enormously
#     (Section 2).
#   - Neural network (Script 06): also scale-sensitive, but it LEARNS
#     which feature combinations matter. KNN treats every feature as
#     equally important unless told otherwise.
# ============================================================ #


# ---- Train/Test Split ----
# Hold out 25% of patients the model never sees during training.
# Same seed and method as all other scripts, so Script 15 can
# compare all models on the identical test patients.
set.seed(42)
train_index <- caret::createDataPartition(ml_data[[target]], p = 0.75, list = FALSE)
train_df <- ml_data[train_index[, 1], ]
test_df  <- ml_data[-train_index[, 1], ]

cat("Train:", nrow(train_df), "| Test:", nrow(test_df), "\n")
cat("Train prevalence:", round(mean(train_df[[target]]) * 100, 1), "%\n")
cat("Test prevalence:", round(mean(test_df[[target]]) * 100, 1), "%\n")

# ---- Factor Setup ----
# Convert categorical variables to factors with explicit levels so the
# 0/1 dummy columns are identical for train and test.
factor_setup <- function(df) {
  df %>%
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
}

train_df <- factor_setup(train_df)
test_df  <- factor_setup(test_df)


# ============================================================ #
# SECTION 2: DATA PREPARATION — WHY SCALING IS CRITICAL
# ============================================================ #
#
# Distance is computed by squaring the difference on each feature
# and adding them up (Euclidean distance, "as the crow flies").
# Imagine two patients:
#     age:    40 vs 41      → difference of 1
#     income: 50,000 vs 58,000 → difference of 8,000
# Squared, income's 64,000,000 utterly swamps age's 1. The model
# would effectively IGNORE age and look only at income, simply
# because income is measured in bigger numbers. Dollars vs years
# is an accident of units, not a statement of importance.
#
# SOLUTION: standardise — subtract the mean and divide by the SD,
# so every feature has mean 0 and SD 1 and gets a fair say.
#
# IMPORTANT: we compute the mean and SD from TRAINING data only and
# re-use those exact numbers on the test set. Using the test set to
# compute them would leak information about the "future" patients
# into the model (data leakage) and flatter our results.
#
# Trees do not need this (they ask "age > 65?", units are irrelevant).
# ============================================================ #

# ---- One-hot encode categories ----
# caret::dummyVars turns each category into 0/1 columns
# (e.g. sex_Male = 1 if Male). Distances need numbers, not words.
dummy_formula <- as.formula(paste("~", paste(features, collapse = " + ")))
dummy_obj     <- caret::dummyVars(dummy_formula, data = train_df)

train_x <- predict(dummy_obj, newdata = train_df)
test_x  <- predict(dummy_obj, newdata = test_df)

cat("After dummy coding:", ncol(train_x), "input features\n")

# ---- Scale using TRAINING statistics only ----
train_means <- colMeans(train_x)
train_sds   <- apply(train_x, 2, sd)
train_sds[train_sds == 0] <- 1   # avoid dividing by zero for constant columns

train_x_scaled <- scale(train_x, center = train_means, scale = train_sds)
test_x_scaled  <- scale(test_x,  center = train_means, scale = train_sds)

train_y <- train_df[[target]]
test_y  <- test_df[[target]]

# caret and e1071 want the outcome as a factor. The FIRST level is "No".
train_y_fac <- factor(train_y, levels = c(0, 1), labels = c("No", "Yes"))
test_y_fac  <- factor(test_y,  levels = c(0, 1), labels = c("No", "Yes"))

# Data frame version for caret::train's formula interface
train_nn <- as.data.frame(train_x_scaled)
train_nn$heart_disease <- train_y_fac
test_nn  <- as.data.frame(test_x_scaled)

cat("Preprocessing complete — scaled", ncol(train_x_scaled), "features\n")

# ---- 2a: Visualise what scaling does to distances ----
# For random pairs of training patients we measure how much of the
# total squared distance each numeric feature contributes. With raw
# units one or two features own almost all of the distance; after
# scaling the shares are far more balanced.
num_feats <- c("age", "income", "physical_activity", "bmi",
               "sbp", "dbp", "cholesterol", "fasting_glucose")
set.seed(42)
pair_i <- sample(nrow(train_x), 5000)
pair_j <- sample(nrow(train_x), 5000)

dist_share <- function(m) {
  d2 <- (m[pair_i, num_feats] - m[pair_j, num_feats])^2   # squared difference per feature
  colMeans(d2) / sum(colMeans(d2))                        # share of total distance
}

share_df <- tibble(
  feature = rep(num_feats, 2),
  share   = c(dist_share(train_x), dist_share(train_x_scaled)),
  version = rep(c("Raw units", "Scaled (mean 0, SD 1)"), each = length(num_feats))
)

p_scale <- ggplot(share_df, aes(x = share, y = reorder(feature, share), fill = version)) +
  geom_col(position = "dodge", width = 0.7) +
  scale_x_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Raw units" = col_pos, "Scaled (mean 0, SD 1)" = col_neg)) +
  labs(
    title    = "Why Scaling Matters for Distance-Based Models",
    subtitle = "Share of the patient-to-patient distance contributed by each feature.\nRaw: income alone is almost all of the distance. Scaled: every feature gets a say.",
    x = "Share of total squared distance", y = NULL, fill = NULL
  ) +
  theme_ml

ggsave(file.path(out_dir, "01_scaling_effect.png"), p_scale,
       width = 10, height = 6.5, dpi = 150, bg = "white")


# ---- Helper functions used throughout this script ----
# Youden's J picks the threshold maximising (sensitivity + specificity - 1).
# We hand it the TRUTH and the PREDICTED PROBABILITIES of whatever data
# we are allowed to use for threshold selection (never the test set).
youden_threshold <- function(truth01, prob) {
  r <- pROC::roc(truth01, prob, quiet = TRUE)
  as.numeric(pROC::coords(r, "best", best.method = "youden", ret = "threshold")[1, 1])
}

# Fast AUC of probabilities against a 0/1 truth vector
auc_of <- function(truth01, prob) as.numeric(pROC::auc(pROC::roc(truth01, prob, quiet = TRUE)))

# Classification metrics at a fixed threshold (the same list as other scripts)
eval_at_threshold <- function(truth01, prob, thr) {
  pred <- factor(ifelse(prob >= thr, 1, 0), levels = c(0, 1), labels = c("No", "Yes"))
  ref  <- factor(truth01,                  levels = c(0, 1), labels = c("No", "Yes"))
  cm   <- caret::confusionMatrix(pred, ref, positive = "Yes")
  prec <- as.numeric(cm$byClass["Pos Pred Value"])
  rec  <- as.numeric(cm$byClass["Sensitivity"])
  list(cm = cm,
       accuracy  = as.numeric(cm$overall["Accuracy"]),
       precision = prec, recall = rec,
       f1 = ifelse(is.na(prec) || (prec + rec) == 0, 0, 2 * prec * rec / (prec + rec)))
}


# ============================================================ #
# SECTION 3: K-NEAREST NEIGHBOURS — CHOOSING k
# ============================================================ #
#
# k is KNN's only real knob, and it IS the bias-variance tradeoff:
#
#   k = 1  : copy the single closest patient. Extremely flexible,
#            follows every quirk of the training data -> HIGH
#            VARIANCE (overfitting). Training accuracy looks perfect
#            because each point is its own nearest neighbour!
#   k = huge: average over a big crowd. Very smooth, ignores local
#            detail -> HIGH BIAS (underfitting). In the extreme,
#            k = n predicts the overall prevalence for everyone.
#
# We pick k by 5-fold cross-validation on the TRAINING data: train on
# 4/5 of it, score the held-out 1/5, rotate. With only ~6% positives,
# small k is hopeless (a handful of neighbours almost always contains
# zero diseased patients), so the grid runs up to large k.
#
# RUNTIME NOTE: KNN must compare every held-out patient to every
# training patient, which is O(n x m) work. With ~19,000 training
# rows this is still quick (a few minutes in total), but it is the
# reason KNN does not scale to millions of rows.
# ============================================================ #

# We stop at k = 401: caret's knn3() is written in C with a fixed-size
# buffer of about 1,000 neighbours. Patients tied at the same distance all
# count (common here, because many features are 0/1 dummies), so larger k
# fails with "too many ties in knn" or can even crash R.
knn_grid <- data.frame(k = c(5, 21, 51, 101, 201, 301, 401))

set.seed(42)
cv_control <- caret::trainControl(
  method          = "cv",
  number          = 5,
  classProbs      = TRUE,             # We need probabilities, not just labels
  summaryFunction = twoClassSummary,  # Reports ROC (AUC), Sens, Spec
  savePredictions = "final"           # Keep the out-of-fold predictions of the best k
)

cat("\nTuning KNN: ", nrow(knn_grid), "values of k x 5 folds\n")
t0 <- Sys.time()
set.seed(42)
knn_tuned <- caret::train(
  heart_disease ~ .,
  data      = train_nn,
  method    = "knn",
  tuneGrid  = knn_grid,
  trControl = cv_control,
  metric    = "ROC"       # Optimise for AUC
)
cat("KNN tuning took", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")

best_k <- knn_tuned$bestTune$k
cat("Best k:", best_k, "| Best CV AUC:", round(max(knn_tuned$results$ROC), 4), "\n")

# ---- 3a: Bias-variance picture ----
# To SEE the tradeoff we also measure AUC on training patients
# themselves for every k (on a 5,000-patient subsample to save time).
# A training patient is his own nearest neighbour, so small k "memorises"
# and looks brilliant on the training data but worse on held-out folds.
set.seed(42)
train_probe <- sample(nrow(train_nn), 5000)
train_auc_by_k <- sapply(knn_grid$k, function(kk) {
  fit <- caret::knn3(x = train_x_scaled, y = train_y_fac, k = kk)
  p   <- predict(fit, newdata = train_x_scaled[train_probe, ], type = "prob")[, "Yes"]
  auc_of(train_y[train_probe], p)
})

k_curve <- tibble(
  k    = rep(knn_tuned$results$k, 2),
  auc  = c(knn_tuned$results$ROC, train_auc_by_k),
  sd   = c(knn_tuned$results$ROCSD, rep(NA_real_, nrow(knn_tuned$results))),
  data = rep(c("Cross-validation (held-out patients)",
               "Training patients (memorisation)"), each = nrow(knn_tuned$results))
)

p_k <- ggplot(k_curve, aes(x = k, y = auc, color = data, fill = data)) +
  geom_ribbon(aes(ymin = auc - sd, ymax = auc + sd), alpha = 0.15, color = NA) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 2.5) +
  geom_vline(xintercept = best_k, linetype = "dashed", color = "grey40") +
  annotate("text", x = best_k, y = min(k_curve$auc), label = paste("best k =", best_k),
           hjust = -0.1, vjust = 0, size = 3.8, fontface = "italic") +
  scale_x_log10(breaks = knn_grid$k) +
  scale_color_manual(values = c("Cross-validation (held-out patients)" = col_pos,
                                "Training patients (memorisation)"     = col_neg)) +
  scale_fill_manual(values  = c("Cross-validation (held-out patients)" = col_pos,
                                "Training patients (memorisation)"     = col_neg)) +
  labs(
    title    = "KNN: Choosing k = The Bias-Variance Tradeoff",
    subtitle = "Small k: great on training data, poor on new patients (high variance / overfit).\nVery large k: too smooth (high bias). The best k sits in between. Band = +/- 1 SD across folds.",
    x = "k (number of neighbours, log scale)", y = "AUC", color = NULL, fill = NULL
  ) +
  theme_ml

ggsave(file.path(out_dir, "02_knn_k_tuning.png"), p_k,
       width = 10, height = 6.5, dpi = 150, bg = "white")

# ---- 3b: Threshold from OUT-OF-FOLD predictions ----
# KNN probabilities are a fraction of k neighbours, so with ~6% prevalence
# the default 0.5 cut-off would almost never flag anyone. We need a
# threshold. WHERE we choose it matters:
#   - Choosing it on the TEST set would let the test answers leak into
#     our decisions and flatter the scores.
#   - Choosing it on the training predictions is also wrong for KNN: each
#     training patient is his own neighbour, so those predictions are
#     over-confident.
# The honest option is the OUT-OF-FOLD (OOF) predictions saved by
# cross-validation: every training patient was scored by a model that
# never saw him. We choose the Youden threshold there, then apply that
# one fixed number to the test set.
oof_knn <- knn_tuned$pred %>%
  dplyr::filter(k == best_k) %>%
  dplyr::arrange(rowIndex)
knn_threshold <- youden_threshold(as.integer(oof_knn$obs == "Yes"), oof_knn$Yes)
cat("KNN threshold (Youden on out-of-fold predictions):", round(knn_threshold, 4), "\n")

# ---- 3c: Test-set evaluation ----
knn_probs <- predict(knn_tuned, newdata = test_nn, type = "prob")[, "Yes"]
roc_knn   <- pROC::roc(test_y, knn_probs, quiet = TRUE)
knn_eval  <- eval_at_threshold(test_y, knn_probs, knn_threshold)

cat("\nKNN (k =", best_k, ") — Test AUC:", round(auc(roc_knn), 4), "\n")
cat("  Accuracy: ", round(knn_eval$accuracy, 4), "\n")
cat("  Precision:", round(knn_eval$precision, 4), "\n")
cat("  Recall:   ", round(knn_eval$recall, 4), "\n")
cat("  F1:       ", round(knn_eval$f1, 4), "\n")

knn_cv      <- knn_tuned$resample
knn_train_auc <- train_auc_by_k[knn_grid$k == best_k]


# ============================================================ #
# SECTION 4: SUPPORT VECTOR MACHINES
# ============================================================ #
#
# SVMs are SLOW on large data: training cost grows roughly with the
# SQUARE (or worse) of the number of rows, because the model compares
# patients with one another. A fit on ~19,000 rows would take far
# longer than on 6,000. So, for teaching, we:
#   - draw a STRATIFIED random subsample of the training set
#     (same ~6% prevalence) of n_svm patients,
#   - tune and train the SVM on that subsample,
#   - still evaluate on the FULL, untouched test set.
# This is a deliberate speed/accuracy tradeoff. It means the SVM sees
# less data than KNN, the forests and the boosters did, which may cost
# it a little AUC. In production you would use a faster solver
# (e.g. linear SVM via LIBLINEAR) or a different model for big data.
# ============================================================ #

n_svm <- 6000
set.seed(42)
svm_idx <- caret::createDataPartition(train_y, p = n_svm / length(train_y), list = FALSE)[, 1]
svm_x   <- train_x_scaled[svm_idx, ]
svm_y   <- train_y_fac[svm_idx]
cat("\nSVM subsample:", nrow(svm_x), "patients,",
    round(mean(svm_y == "Yes") * 100, 1), "% prevalence\n")

# ---- Class weights (imbalance fix) ----
# With ~6% positives an unweighted SVM can place its margin almost
# entirely to suit the 94% majority and effectively ignore the sick
# patients. CLASS WEIGHTS make a mistake on a "Yes" patient count w_pos
# times as much as a mistake on a "No" patient, where w_pos = (No count /
# Yes count) ~ 16, so both classes carry equal total weight. We will
# measure how much this matters in Section 4c.
w_pos <- as.numeric(sum(svm_y == "No") / sum(svm_y == "Yes"))
svm_w <- c(No = 1, Yes = w_pos)

# Pre-built CV folds on the subsample, reused for every setting so all
# settings are compared on exactly the same splits (a fair contest).
set.seed(42)
svm_folds <- caret::createFolds(svm_y, k = 3, returnTrain = FALSE)

# AUC of one SVM setting across the CV folds.
# e1071 returns a "decision value" = signed distance from the margin
# boundary. Higher on the "No" side by its convention, so we negate it
# to get a score that is higher for "Yes". We only need ranking for AUC,
# so no probabilities are required while tuning (this makes tuning faster).
svm_cv_auc <- function(kernel, cost, gamma = NULL, class_w = svm_w) {
  sapply(svm_folds, function(hold) {
    fit <- e1071::svm(
      x = svm_x[-hold, ], y = svm_y[-hold],
      type = "C-classification", kernel = kernel, cost = cost,
      gamma = if (is.null(gamma)) 1 / ncol(svm_x) else gamma,
      class.weights = class_w, scale = FALSE   # already scaled by us (train stats only)
    )
    dv <- attributes(predict(fit, svm_x[hold, ], decision.values = TRUE))$decision.values
    auc_of(as.integer(svm_y[hold] == "Yes"), -as.numeric(dv))
  })
}

# ---- 4a: Linear SVM — straight boundary ----
cat("\nTuning linear SVM (cost only)...\n")
t0 <- Sys.time()
lin_grid <- tibble(cost = c(0.001, 0.01, 0.1, 1))
lin_grid$cv_auc <- sapply(lin_grid$cost, function(cc) mean(svm_cv_auc("linear", cc)))
print(as.data.frame(lin_grid))

# ---- 4b: RBF SVM — curved boundary, tune cost AND gamma ----
# 3 costs x 3 gammas x 3 folds = 27 fits on ~4,000 rows each. Kept small
# on purpose; a real project would use a wider grid, ideally in parallel.
cat("Tuning RBF SVM (cost x gamma grid)...\n")
rbf_grid <- expand.grid(cost = c(0.01, 0.1, 1), gamma = c(0.001, 0.005, 0.02))
rbf_fold_auc <- vector("list", nrow(rbf_grid))
for (i in seq_len(nrow(rbf_grid))) {
  rbf_fold_auc[[i]] <- svm_cv_auc("radial", rbf_grid$cost[i], rbf_grid$gamma[i])
}
rbf_grid$cv_auc    <- sapply(rbf_fold_auc, mean)
rbf_grid$cv_auc_sd <- sapply(rbf_fold_auc, sd)
cat("SVM tuning took", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
print(rbf_grid)

best_rbf   <- rbf_grid[which.max(rbf_grid$cv_auc), ]
best_lin   <- lin_grid[which.max(lin_grid$cv_auc), ]
cat("Best RBF: cost =", best_rbf$cost, "gamma =", best_rbf$gamma,
    "| CV AUC:", round(best_rbf$cv_auc, 4), "\n")
cat("Best linear: cost =", best_lin$cost, "| CV AUC:", round(best_lin$cv_auc, 4), "\n")

p_svm_tune <- rbf_grid %>%
  dplyr::mutate(cost = factor(cost), gamma = factor(gamma)) %>%
  ggplot(aes(x = gamma, y = cost, fill = cv_auc)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = round(cv_auc, 3)), size = 4, fontface = "bold") +
  scale_fill_gradient(low = "#FFCDD2", high = "#1B5E20") +
  labs(
    title    = "RBF SVM Tuning — CV AUC by cost and gamma",
    subtitle = paste0("Subsample of ", n_svm, " patients, 3-fold CV. Green = better.\n",
                      "High cost + high gamma = wiggly, overfit boundary; low values = smooth, may underfit."),
    x = "gamma (reach of each patient's influence)", y = "cost C (penalty for margin violations)",
    fill = "CV AUC"
  ) +
  theme_ml +
  theme(panel.grid = element_blank())

ggsave(file.path(out_dir, "03_svm_tuning_heatmap.png"), p_svm_tune,
       width = 9, height = 6.5, dpi = 150, bg = "white")

# ---- 4c: Does the class weighting actually help? ----
# Re-run the best RBF setting WITHOUT weights, same folds, and compare.
# We also count how many true cases each version flags using the SVM's
# own default labels (no threshold tuning).
auc_unweighted <- mean(svm_cv_auc("radial", best_rbf$cost, best_rbf$gamma, class_w = NULL))
cat("\nClass-weight check (same folds, best RBF setting):\n")
cat("  CV AUC WITHOUT class weights:", round(auc_unweighted, 4), "\n")
cat("  CV AUC WITH class weights:   ", round(best_rbf$cv_auc, 4), "\n")

hold <- svm_folds[[1]]
for (w in list(NULL, svm_w)) {
  fit  <- e1071::svm(svm_x[-hold, ], svm_y[-hold], kernel = "radial",
                     cost = best_rbf$cost, gamma = best_rbf$gamma,
                     class.weights = w, scale = FALSE)
  pred <- predict(fit, svm_x[hold, ])
  rec  <- mean(pred[svm_y[hold] == "Yes"] == "Yes")
  cat(sprintf("  %-18s true cases caught with default labels: %5.1f%%  | patients flagged: %5.1f%%\n",
              ifelse(is.null(w), "no class weights", "class weights"),
              100 * rec, 100 * mean(pred == "Yes")))
}
# TEACHING POINT: this is not just a threshold trick. Without weights the
# margin itself is placed badly for the rare class, so even the RANKING of
# patients (which AUC measures) is worse. Imbalance needs handling when
# the model is TRAINED, not only when labels are assigned afterwards.

# ---- 4d: Fit final SVM and get probabilities ----
# probability = TRUE makes e1071 fit an extra sigmoid ("Platt scaling")
# on top of the margins, converting distances to probabilities. It does
# an internal 5-fold CV to do so, which is why it is slower.
t0 <- Sys.time()
set.seed(42)
svm_final <- e1071::svm(
  x = svm_x, y = svm_y, type = "C-classification", kernel = "radial",
  cost = best_rbf$cost, gamma = best_rbf$gamma, class.weights = svm_w,
  probability = TRUE, scale = FALSE
)
svm_prob_fun <- function(model, newx) {
  attr(predict(model, newx, probability = TRUE), "probabilities")[, "Yes"]
}

# ---- 4e: Threshold from out-of-fold predictions on the subsample ----
# As with KNN, the final model has seen every subsample patient, so its
# predictions for them are too flattering. We refit the best setting on
# 2/3 of the subsample and score the remaining 1/3, rotating through the
# 3 folds. Every subsample patient is then scored by a model that never
# saw him; the Youden threshold is chosen from these honest scores.
oof_svm <- rep(NA_real_, length(svm_y))
for (hold in svm_folds) {
  set.seed(42)
  fit <- e1071::svm(x = svm_x[-hold, ], y = svm_y[-hold], type = "C-classification",
                    kernel = "radial", cost = best_rbf$cost, gamma = best_rbf$gamma,
                    class.weights = svm_w, probability = TRUE, scale = FALSE)
  oof_svm[hold] <- svm_prob_fun(fit, svm_x[hold, ])
}
svm_threshold <- youden_threshold(as.integer(svm_y == "Yes"), oof_svm)
cat("SVM threshold (Youden on out-of-fold predictions):", round(svm_threshold, 4), "\n")
cat("Final SVM fitting + OOF threshold took",
    round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")

# ---- 4f: Test-set evaluation (RBF) ----
svm_probs <- svm_prob_fun(svm_final, test_x_scaled)
roc_svm   <- pROC::roc(test_y, svm_probs, quiet = TRUE)
svm_eval  <- eval_at_threshold(test_y, svm_probs, svm_threshold)

cat("\nSVM (RBF) — Test AUC:", round(auc(roc_svm), 4), "\n")
cat("  Accuracy: ", round(svm_eval$accuracy, 4), "\n")
cat("  Precision:", round(svm_eval$precision, 4), "\n")
cat("  Recall:   ", round(svm_eval$recall, 4), "\n")
cat("  F1:       ", round(svm_eval$f1, 4), "\n")

# Linear vs RBF on the test set (for the lesson: is a curved boundary needed?)
svm_lin <- e1071::svm(x = svm_x, y = svm_y, type = "C-classification", kernel = "linear",
                      cost = best_lin$cost, class.weights = svm_w, scale = FALSE)
lin_dv   <- as.numeric(attributes(predict(svm_lin, test_x_scaled, decision.values = TRUE))$decision.values)
lin_auc  <- auc_of(test_y, -lin_dv)
cat("\nKernel comparison on the TEST set:\n")
cat("  Linear SVM AUC:", round(lin_auc, 4), "\n")
cat("  RBF SVM AUC:   ", round(as.numeric(auc(roc_svm)), 4), "\n")
cat("  If the two are close, the true boundary is nearly straight and the extra\n")
cat("  flexibility of the RBF kernel buys little (compare with logistic regression, Script 01).\n")

svm_train_auc <- auc_of(as.integer(svm_y == "Yes"), svm_prob_fun(svm_final, svm_x))
cat("SVM train AUC (on its subsample):", round(svm_train_auc, 4), "\n")


# ============================================================ #
# SECTION 5: VISUALISATIONS
# ============================================================ #

# ---- 5a: ROC comparison (KNN, SVM, plus earlier models if available) ----
# Earlier scripts saved their test-set probabilities on the SAME test
# patients; we load them for context.
prev_models <- list(
  list(name = "Logistic Regression", dir = "Logistic_Regression", file = "test_predictions_logistic.rds"),
  list(name = "Random Forest",       dir = "Random_Forest",       file = "test_predictions_rf.rds"),
  list(name = "XGBoost",             dir = "Boosting",            file = "test_predictions_xgboost.rds")
)

roc_list <- list(
  tibble(fpr = 1 - roc_knn$specificities, tpr = roc_knn$sensitivities,
         model = paste0("KNN, k = ", best_k, " (", round(auc(roc_knn), 3), ")")),
  tibble(fpr = 1 - roc_svm$specificities, tpr = roc_svm$sensitivities,
         model = paste0("SVM, RBF (", round(auc(roc_svm), 3), ")"))
)
for (m in prev_models) {
  fpath <- file.path("Outputs", m$dir, m$file)
  if (file.exists(fpath)) {
    pp <- readRDS(fpath)
    rr <- pROC::roc(test_y, pp, quiet = TRUE)
    roc_list[[length(roc_list) + 1]] <- tibble(
      fpr = 1 - rr$specificities, tpr = rr$sensitivities,
      model = paste0(m$name, " (", round(auc(rr), 3), ")"))
  }
}
roc_df <- dplyr::bind_rows(roc_list)
model_cols <- scales::hue_pal()(length(unique(roc_df$model)))
names(model_cols) <- unique(roc_df$model)
model_cols[1] <- "#FF9800"   # KNN orange
model_cols[2] <- col_pos     # SVM red

p_roc <- ggplot(roc_df, aes(x = fpr, y = tpr, color = model)) +
  geom_line(aes(linewidth = ifelse(model %in% names(model_cols)[1:2], "bold", "normal"))) +
  geom_abline(linetype = "dashed", color = "grey60") +
  scale_linewidth_manual(values = c("bold" = 1.4, "normal" = 0.8), guide = "none") +
  scale_color_manual(values = model_cols) +
  labs(
    title    = "ROC Comparison — KNN and SVM vs Earlier Models",
    subtitle = "Test set. Each curve shows a model's tradeoff between catching cases and false alarms.\nAUC in legend. Differences of ~0.01 are within noise on one split.",
    x = "False Positive Rate (1 - Specificity)", y = "True Positive Rate (Sensitivity)",
    color = "Model (test AUC)"
  ) +
  theme_ml + theme(legend.text = element_text(size = 9))

ggsave(file.path(out_dir, "04_roc_comparison.png"), p_roc,
       width = 11, height = 7.5, dpi = 150, bg = "white")

# ---- 5b: Confusion matrices ----
cm_plot <- function(ev, title, thr) {
  d <- as.data.frame(ev$cm$table)
  d$Label <- c("True Negative", "False Positive", "False Negative\n(MISSED case)", "True Positive")
  ggplot(d, aes(x = Reference, y = Prediction, fill = Label)) +
    geom_tile(color = "white", linewidth = 2) +
    geom_text(aes(label = paste0(Label, "\nn = ", Freq)),
              size = 3.8, color = "white", fontface = "bold") +
    scale_fill_manual(values = c("True Negative" = col_good, "False Positive" = "#FF9800",
                                 "False Negative\n(MISSED case)" = col_pos,
                                 "True Positive" = col_neg), guide = "none") +
    labs(title = title, subtitle = paste0("Threshold: ", round(thr, 3)), x = "Actual", y = "Predicted") +
    theme_ml + theme(panel.grid = element_blank())
}
p_cm <- cm_plot(knn_eval, paste0("KNN (k = ", best_k, ")"), knn_threshold) +
  cm_plot(svm_eval, "SVM (RBF)", svm_threshold) +
  plot_annotation(title = "Confusion Matrices on the Test Set",
                  subtitle = "Thresholds were chosen on out-of-fold training predictions, never on the test set.",
                  theme = theme_annotation)

ggsave(file.path(out_dir, "05_confusion_matrix.png"), p_cm,
       width = 13, height = 6.5, dpi = 150, bg = "white")

# ---- 5c: Decision boundaries (age x SBP slice) ----
# We vary age and SBP on a grid and hold every other feature at a
# TYPICAL value: the median for numbers, the most common level for
# categories. (Using one random patient's values instead would draw the
# map for that one individual, not for a typical one.)
mode_level <- function(x) names(sort(table(x), decreasing = TRUE))[1]
template_row <- train_df[1, features]
for (f in features) {
  if (is.numeric(train_df[[f]])) {
    template_row[[f]] <- median(train_df[[f]])
  } else {
    # Copy an actual value from the data so the factor keeps its exact
    # type (some of ours are ORDERED factors, which dummy-code differently
    # from plain factors).
    template_row[[f]] <- train_df[[f]][match(mode_level(train_df[[f]]), as.character(train_df[[f]]))]
  }
}

grid_2d <- expand.grid(
  age = seq(min(train_df$age), max(train_df$age), length.out = 60),
  sbp = seq(min(train_df$sbp), max(train_df$sbp), length.out = 60)
)
grid_df <- template_row[rep(1, nrow(grid_2d)), ]
rownames(grid_df) <- NULL
grid_df$age <- grid_2d$age
grid_df$sbp <- grid_2d$sbp

# Same dummy coding + the SAME train-only scaling as the real data
grid_x <- scale(predict(dummy_obj, newdata = grid_df), center = train_means, scale = train_sds)
grid_2d$KNN <- predict(knn_tuned, newdata = as.data.frame(grid_x), type = "prob")[, "Yes"]
grid_2d$SVM <- svm_prob_fun(svm_final, grid_x)

boundary_plot <- function(col, thr, title) {
  ggplot(grid_2d, aes(x = age, y = sbp, fill = .data[[col]])) +
    geom_tile() +
    # inherit.aes = FALSE: contour lines only need x, y, z (not the fill colour)
    geom_contour(aes(x = age, y = sbp, z = .data[[col]]), inherit.aes = FALSE,
                 breaks = thr, color = "black", linewidth = 0.8, linetype = "dashed") +
    scale_fill_gradient2(low = col_neg, mid = "white", high = col_pos,
                         midpoint = thr, limits = c(0, max(grid_2d$KNN, grid_2d$SVM)),
                         name = "P(disease)") +
    labs(title = title, x = "Age", y = "Systolic BP") +
    theme_ml
}
p_bound <- boundary_plot("KNN", knn_threshold, paste0("KNN (k = ", best_k, ")")) +
  boundary_plot("SVM", svm_threshold, "SVM (RBF kernel)") +
  plot_annotation(
    title    = "Decision Boundaries — Age x Systolic BP Slice",
    subtitle = "All other features held at typical values. Dashed line = chosen threshold.\nKNN is blocky and local; the RBF SVM draws a smoother curve.",
    theme = theme_annotation)

ggsave(file.path(out_dir, "06_decision_boundaries.png"), p_bound,
       width = 13, height = 6.5, dpi = 150, bg = "white")

# ---- 5d: Linear vs RBF kernel, and PR baseline ----
# A model that ranks patients at random has precision equal to prevalence
# (~6%). Because the positive class is rare, the Precision-Recall (PR)
# view is often more informative than ROC; this is the reference line.
cat("\nPrecision baseline (random ranking) = prevalence =",
    round(mean(test_y) * 100, 1), "%\n")


# ============================================================ #
# SECTION 6: SAVE RESULTS
# ============================================================ #
# Same tibble format as Scripts 01-04 and 06, so Script 15 can load
# KNN and SVM exactly like every other model.
# cv_auc_*: KNN = 5-fold CV at best k; SVM = 3-fold CV on the subsample.
# train_auc: KNN is on a 5,000-patient probe and SVM on its subsample.
results_knn <- tibble(
  model          = "KNN",
  target         = "heart_disease",
  auc            = round(as.numeric(auc(roc_knn)), 4),
  accuracy       = round(knn_eval$accuracy, 4),
  precision      = round(knn_eval$precision, 4),
  recall         = round(knn_eval$recall, 4),
  f1             = round(knn_eval$f1, 4),
  cv_auc_mean    = round(mean(knn_cv$ROC), 4),
  cv_auc_sd      = round(sd(knn_cv$ROC), 4),
  train_auc      = round(knn_train_auc, 4),
  threshold_used = round(knn_threshold, 4)
)

best_fold_auc <- rbf_fold_auc[[which.max(rbf_grid$cv_auc)]]
results_svm <- tibble(
  model          = "SVM",
  target         = "heart_disease",
  auc            = round(as.numeric(auc(roc_svm)), 4),
  accuracy       = round(svm_eval$accuracy, 4),
  precision      = round(svm_eval$precision, 4),
  recall         = round(svm_eval$recall, 4),
  f1             = round(svm_eval$f1, 4),
  cv_auc_mean    = round(mean(best_fold_auc), 4),
  cv_auc_sd      = round(sd(best_fold_auc), 4),
  train_auc      = round(svm_train_auc, 4),
  threshold_used = round(svm_threshold, 4)
)

saveRDS(results_knn, file.path(out_dir, "results_knn.rds"))
saveRDS(results_svm, file.path(out_dir, "results_svm.rds"))
saveRDS(knn_probs,   file.path(out_dir, "test_predictions_knn.rds"))
saveRDS(svm_probs,   file.path(out_dir, "test_predictions_svm.rds"))

cat("\nResults saved to:", out_dir, "\n")
print(dplyr::bind_rows(results_knn, results_svm))


# ============================================================ #
# SECTION 7: SUMMARY & WHAT WE LEARNED
# ============================================================ #
cat("\n========================================\n")
cat("KNN & SVM — FINAL SUMMARY\n")
cat("========================================\n")
cat("KNN  : k =", best_k, "| test AUC", round(auc(roc_knn), 4),
    "| CV AUC", round(mean(knn_cv$ROC), 4), "\n")
cat("SVM  : RBF cost =", best_rbf$cost, ", gamma =", best_rbf$gamma,
    "| test AUC", round(auc(roc_svm), 4), "(trained on", n_svm, "patients)\n")
cat("Linear SVM test AUC:", round(lin_auc, 4), "\n")
#
# WHAT WE LEARNED:
#
# 1. KNN and SVM are DISTANCE-based. Features must be scaled, and the
#    scaling numbers must come from the TRAINING data only.
#
# 2. KNN has no training phase; all the work happens at prediction time.
#    Its single knob k controls bias vs variance: small k memorises
#    (overfits), huge k over-smooths (underfits). With a rare outcome
#    (~6%) the best k is large because small neighbourhoods rarely
#    contain a single diseased patient.
#
# 3. SVM finds the widest-margin boundary. cost controls how strictly
#    margin violations are punished; gamma (RBF) controls how wiggly the
#    boundary is. Tune both by cross-validation, and expect to compromise
#    on data size because SVM training is slow.
#
# 4. If linear and RBF SVMs score about the same, the data has little
#    nonlinear structure for the kernel to exploit.
#
# 5. With imbalanced data, accuracy is misleading. Class weights or a
#    tuned threshold are needed to actually flag the minority class. Choose
#    the threshold on out-of-fold TRAINING predictions, never on the test set.
#
# 6. On tabular data like ours, tree ensembles (Scripts 03-04) usually match
#    or beat KNN/SVM and are far less fussy about scaling. KNN and SVM are
#    best understood as ideas that reappear elsewhere: "similar items sit close
#    together" is the core of embeddings and semantic search (Script 17).
#
# WHEN TO USE KNN: small data, few features, a quick baseline, or when you
#   want predictions explained by "patients most like you".
# WHEN TO USE SVM: medium-size data with clear margins, high-dimensional
#   data (text, genomics) where linear SVMs shine.
# WHEN TO AVOID: very large n (both are slow), many irrelevant features
#   (distances become meaningless — the "curse of dimensionality").
# ============================================================
