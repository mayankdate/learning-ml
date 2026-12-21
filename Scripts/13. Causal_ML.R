# ============================================================ #
# 13 — Causal ML: From Prediction to Causation
# ============================================================ #
# Purpose: Teach the fundamental difference between PREDICTION
#   and CAUSATION. All previous scripts asked "can we predict
#   heart disease?" This script asks "does smoking CAUSE heart
#   disease, or does it just predict it?"
#
# We cover:
#   1. Prediction vs causation — why they're different
#   2. Confounding — why naive associations are misleading
#   3. Propensity scores — balancing treated vs untreated groups
#   4. Inverse Probability Weighting (IPW) — causal effect estimation
#   5. Causal Forests (grf) — heterogeneous treatment effects
#   6. Double/Debiased ML (DML) — a short cross-fitted version (Section 7B)
#
# Treatment: smoking (Current vs Never)
# Outcome: heart_disease (binary: 0/1)
# ============================================================ #

rm(list = ls())
if (!is.null(dev.list())) dev.off()
gc()

# ---- Packages ----
pacman::p_load(
  dplyr, tidyr, stringr, forcats, tibble, purrr,
  ggplot2, patchwork, scales,
  caret, pROC,
  grf,           # Generalized Random Forests (Causal Forest)
  glmnet,        # For propensity score estimation
  here           # Finds the project root folder (see setwd below)
)

# ---- Working directory ----
# All paths below are relative to the project root (the folder that holds the
# .Rproj file). here::here() finds that folder from wherever you run the script
# (RStudio, VS Code, or the command line), unlike rstudioapi, which only works
# inside RStudio.
setwd(here::here())
dir.create("Outputs/Causal_ML", showWarnings = FALSE, recursive = TRUE)
out_dir <- "Outputs/Causal_ML"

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

col_treat   <- "#E53935"   # Red = treated (smokers)
col_control <- "#1565C0"   # Blue = control (never smokers)
col_effect  <- "#43A047"   # Green = causal effect


# ============================================================ #
# SECTION 1: PREDICTION VS CAUSATION
# ============================================================ #
#
# THE KEY DISTINCTION:
#
# PREDICTION (Scripts 01–12):
#   "Given a patient's features, what is the probability of
#    heart disease?" → Used for: screening, risk scores, triage.
#   We don't care WHY the prediction works, only that it's accurate.
#   Age predicts heart disease. Wearing reading glasses predicts it too
#   (because old people wear them). Both are useful for prediction.
#
# CAUSATION (this script):
#   "If we INTERVENED and made this patient stop smoking, would
#    their heart disease risk decrease?" → Used for: treatment
#    decisions, policy, clinical guidelines.
#   We care about the MECHANISM. Reading glasses don't CAUSE heart
#   disease — removing them wouldn't help. Smoking might CAUSE it —
#   quitting might help. Causation answers "what if we did X?"
#
# WHY IS THIS HARD?
#   We can't observe what WOULD HAVE happened if a smoker hadn't smoked.
#   This is the "fundamental problem of causal inference" — we can
#   never observe both potential outcomes for the same person.
#
# THE NAIVE APPROACH (AND WHY IT FAILS):
#   Compare heart disease rates: smokers vs non-smokers.
#   If smokers have higher rates → "smoking causes heart disease"?
#   NOT NECESSARILY. Smokers might also be older, poorer, less
#   educated, heavier drinkers. These CONFOUNDERS make the
#   naive comparison misleading. The difference we see is a mix
#   of the causal effect of smoking AND the effects of confounders.
#
# CONFOUNDERS:
#   Variables that affect BOTH the treatment (smoking) AND the
#   outcome (heart disease). If we don't account for them, we
#   get a biased estimate of the causal effect.
#   Example: Age → affects both smoking likelihood AND heart disease risk.
#   If older people smoke more AND get more heart disease, the naive
#   smoking-heart disease association is inflated by age.
#
# THE SOLUTION — THREE APPROACHES:
#
# 1. PROPENSITY SCORE / IPW:
#    Model P(smoking | confounders) for each patient.
#    Reweight the data so treated and control groups look similar
#    on confounders. Then the reweighted comparison is causal.
#
# 2. CAUSAL FOREST (grf):
#    A modified Random Forest that estimates HETEROGENEOUS treatment
#    effects — how the causal effect VARIES across patients.
#    "Smoking increases risk by 5% on average, but by 12% for
#    elderly patients with high cholesterol."
#
# 3. DOUBLE/DEBIASED ML:
#    Use ML to flexibly model BOTH the treatment and outcome,
#    then estimate the causal effect from the residuals.
#    Conceptually: "After ML removes confounding, what's left
#    is the causal effect."
#
# ------------------------------------------------------------ #
# THE CAUSAL PICTURE (a DAG = Directed Acyclic Graph)
# ------------------------------------------------------------ #
# A DAG is a drawing where an arrow A -> B means "A causes B". Before
# any statistics, decide which variables belong WHERE in this picture.
# In our (synthetic) data, the story is:
#
#        age, sex, education  (pre-treatment: they come BEFORE smoking)
#            |         \
#            v          \
#         SMOKING ---------------------> HEART DISEASE
#            |                                ^
#            v                                |
#   bmi, sbp, dbp, cholesterol, glucose ------+
#   (mediators: smoking CHANGES them, and they in turn affect the heart)
#
# Three kinds of variable, three different jobs:
#   - CONFOUNDER: causes both smoking and heart disease (age, sex, education
#     here). We MUST adjust for these.
#   - MEDIATOR: sits ON the pathway smoking -> mediator -> heart disease.
#     Smoking raises blood pressure and cholesterol, and those raise heart
#     disease risk. That is PART of how smoking harms the heart. If we adjust
#     for mediators we block that pathway and estimate only the leftover
#     "direct" effect, which underestimates the total effect of smoking.
#   - COLLIDER (not used here): caused by two other variables; adjusting for
#     it can CREATE false associations.
# Rule of thumb: adjust only for variables measured BEFORE the treatment.
# That is why our adjustment set below is demographics only, and bmi, sbp,
# dbp, cholesterol and fasting_glucose are deliberately LEFT OUT.
# (For your own data you can draw a DAG with the `dagitty` R package or
# at dagitty.net.)
#
# ------------------------------------------------------------ #
# THE ASSUMPTIONS THAT MAKE "ADJUSTED" MEAN "CAUSAL"
# ------------------------------------------------------------ #
# No method below is magic. Each estimate is causal ONLY IF these hold:
#   1. NO UNMEASURED CONFOUNDING (exchangeability): after adjusting for our
#      confounders, nothing else causes both smoking and heart disease.
#      This can never be proven from data; it comes from subject knowledge.
#      (It holds here by construction, because we wrote the data generator.)
#   2. POSITIVITY (overlap): every kind of patient has some chance of being
#      a smoker AND of being a non-smoker (propensity strictly between 0
#      and 1). Otherwise there is nobody to compare against.
#   3. CONSISTENCY / SUTVA: "smoking" means one well-defined thing, and one
#      person's smoking does not change another person's outcome.
# ============================================================ #


# ============================================================ #
# SECTION 2: DATA PREPARATION
# ============================================================ #

# ---- Load Data ----
ml_data <- readRDS("Data/ml_teaching_data.rds")

# Focus on Current Smokers vs Never Smokers (drop Former for clean comparison)
# This makes the "treatment" binary: smoked (1) vs never smoked (0)
ml_data <- ml_data %>%
  dplyr::filter(smoking_status %in% c("Never", "Current")) %>%
  dplyr::mutate(
    treatment = as.integer(smoking_status == "Current"),
    sex       = factor(sex),
    race      = factor(race),
    education = factor(education,
                       levels = c("Less than HS", "High School", "Some College",
                                  "Bachelor's", "Graduate")),
    alcohol_use = factor(alcohol_use,
                         levels = c("None", "Light", "Moderate", "Heavy"))
  )

cat("After filtering to Current vs Never smokers:", nrow(ml_data), "patients\n")
cat("Treatment (Current smoker):", sum(ml_data$treatment), "(",
    round(mean(ml_data$treatment) * 100, 1), "%)\n")
cat("Heart disease rate — Smokers:", round(mean(ml_data$heart_disease[ml_data$treatment == 1]) * 100, 1),
    "% | Non-smokers:", round(mean(ml_data$heart_disease[ml_data$treatment == 0]) * 100, 1), "%\n")

# Confounders: PRE-TREATMENT variables that could affect both smoking and
# heart disease (see the DAG in Section 1).
# We deliberately do NOT include bmi, sbp, dbp, cholesterol, fasting_glucose:
# in this dataset smoking raises blood pressure and cholesterol, and those in
# turn raise heart disease risk, so they are MEDIATORS (part of smoking's
# effect), not confounders. Adjusting for them would "adjust away" part of
# the very effect we want to measure.
# We also leave out alcohol_use and physical_activity: they are measured at
# the same time as smoking, so we cannot be sure they come BEFORE it, and
# in this data they neither drive smoking nor heart disease directly.
confounders <- c("age", "sex", "race", "education", "income")

outcome <- "heart_disease"


# ============================================================ #
# SECTION 3: THE NAIVE ESTIMATE (BIASED)
# ============================================================ #
# Just compare outcomes between groups — ignoring confounders.

naive_diff <- mean(ml_data$heart_disease[ml_data$treatment == 1]) -
  mean(ml_data$heart_disease[ml_data$treatment == 0])

cat("\n--- Naive Estimate (unadjusted) ---\n")
cat("Heart disease rate difference (smoker - non-smoker):",
    round(naive_diff * 100, 2), "percentage points\n")
cat("This is the ASSOCIATION, not the causal effect.\n")
cat("It's biased by confounders (age, sex, education, etc.)\n")


# ============================================================ #
# SECTION 4: CHECK FOR CONFOUNDING
# ============================================================ #
# Show that smokers and non-smokers differ on confounders.
# If they're identical on confounders, naive comparison = causal.
# If they differ, we need adjustment.

# ---- 4a: Covariate Balance Before Adjustment ----
# We check balance on every column of the design matrix (numeric variables plus
# the dummy 0/1 columns for sex, race and education), so categorical
# confounders are checked too.
ps_formula <- as.formula(paste("~", paste(confounders, collapse = " + ")))
ps_matrix  <- model.matrix(ps_formula, data = ml_data)[, -1]
balance_vars <- colnames(ps_matrix)
trt <- ml_data$treatment

# Standardized mean difference (SMD) = difference in means / POOLED SD,
# where pooled SD = sqrt((var in treated + var in control) / 2).
# Using the pooled SD of the two groups (rather than the SD of everyone mixed
# together) is the standard definition, and the SD is held fixed (computed
# BEFORE weighting) so that "before" and "after" are on the same scale.
pooled_sds <- apply(ps_matrix, 2, function(col) {
  sqrt((var(col[trt == 1]) + var(col[trt == 0])) / 2)
})

balance_before <- purrr::map_dfr(balance_vars, function(var) {
  treated_mean <- mean(ps_matrix[trt == 1, var])
  control_mean <- mean(ps_matrix[trt == 0, var])
  smd <- (treated_mean - control_mean) / pooled_sds[var]
  tibble(variable = var, treated = treated_mean, control = control_mean,
         smd = round(smd, 3))
})

cat("\nCovariate balance (before adjustment):\n")
print(as.data.frame(balance_before))
cat("SMD > 0.1 suggests meaningful imbalance\n")

p_balance_before <- ggplot(balance_before, aes(x = abs(smd), y = variable)) +
  geom_point(size = 3, color = col_treat) +
  geom_vline(xintercept = 0.1, linetype = "dashed", color = "grey50") +
  annotate("text", x = 0.1, y = 0.5, label = "SMD = 0.1 threshold",
           hjust = -0.1, size = 3, color = "grey40") +
  labs(
    title    = "Covariate Balance — Before Adjustment",
    subtitle = "Standardized Mean Difference (SMD) between smokers and non-smokers.\nSMD > 0.1 (right of dashed line) = meaningful imbalance = confounding.",
    x = "|Standardized Mean Difference|", y = NULL
  ) +
  theme_ml

print(p_balance_before)
ggsave(file.path(out_dir, "01_balance_before.png"), p_balance_before,
       width = 10, height = 6, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 5: PROPENSITY SCORES
# ============================================================ #
#
# WHAT IS A PROPENSITY SCORE?
#   P(treatment = 1 | confounders) — the probability of being a
#   smoker given a patient's other characteristics.
#
# WHY IS THIS USEFUL?
#   If two patients have the same propensity score (same probability
#   of being a smoker), then ANY difference in their outcomes is
#   not due to confounders — because the confounders are balanced
#   at that propensity score level.
#
# HOW WE USE IT:
#   Inverse Probability Weighting (IPW):
#     Smokers get weight = 1 / P(smoking)
#     Non-smokers get weight = 1 / (1 - P(smoking))
#   This upweights smokers who look like non-smokers (rare smokers)
#   and non-smokers who look like smokers (rare non-smokers),
#   creating a "pseudo-population" where confounders are balanced.

# ---- 5a: Estimate Propensity Score ----
# Use logistic regression (via glmnet) to predict treatment from confounders
# (ps_formula and ps_matrix were built in Section 4a)

set.seed(42)
ps_model <- glmnet::cv.glmnet(
  x = ps_matrix, y = ml_data$treatment,
  family = "binomial", alpha = 0, nfolds = 5
)

ml_data$propensity_score <- as.numeric(predict(ps_model, newx = ps_matrix,
                                               s = "lambda.min", type = "response"))

cat("\nPropensity score distribution:\n")
cat("  Smokers — Mean:", round(mean(ml_data$propensity_score[ml_data$treatment == 1]), 3),
    "| SD:", round(sd(ml_data$propensity_score[ml_data$treatment == 1]), 3), "\n")
cat("  Non-smokers — Mean:", round(mean(ml_data$propensity_score[ml_data$treatment == 0]), 3),
    "| SD:", round(sd(ml_data$propensity_score[ml_data$treatment == 0]), 3), "\n")


# ---- 5b: Propensity Score Distribution ----
p_ps <- ggplot(ml_data, aes(x = propensity_score,
                            fill = factor(treatment, labels = c("Never", "Current")))) +
  geom_histogram(bins = 50, alpha = 0.6, position = "identity", color = "white") +
  scale_fill_manual(values = c("Never" = col_control, "Current" = col_treat)) +
  labs(
    title    = "Propensity Score Distribution by Treatment Group",
    subtitle = "OVERLAP is critical — we can only estimate causal effects where both\ngroups have similar propensity scores. Regions with no overlap are dropped.",
    x = "Propensity Score (probability of being a smoker)",
    y = "Count",
    fill = "Smoking Status"
  ) +
  theme_ml

print(p_ps)
ggsave(file.path(out_dir, "02_propensity_scores.png"), p_ps,
       width = 10, height = 6, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 6: IPW — INVERSE PROBABILITY WEIGHTING
# ============================================================ #
#
# IPW creates a "pseudo-population" where confounders are balanced.
# Each patient gets a weight:
#   Treated:   w = 1 / P(treatment)
#   Control:   w = 1 / (1 - P(treatment))
#
# Then the weighted difference in outcomes = Average Treatment Effect (ATE).

# ---- 6a: Compute IPW Weights ----
# Clip propensity scores to avoid extreme weights (standard practice).
# CAUTION: clipping is not free. A patient with a true propensity of 0.01
# gets weight 1/0.05 = 20 instead of 100, which reduces noise, but the
# weighted pseudo-population no longer matches the real population exactly
# for those extreme patients. In effect we trade a little BIAS for less
# VARIANCE, and the number we estimate drifts away from the pure ATE (average
# effect over everyone) towards "the effect among patients with overlap".
# Always report how many patients were clipped (printed below).
ps_clipped <- pmax(pmin(ml_data$propensity_score, 0.95), 0.05)
cat("\nPatients clipped by the 0.05/0.95 rule:",
    sum(ml_data$propensity_score < 0.05 | ml_data$propensity_score > 0.95), "\n")

ml_data$ipw_weight <- ifelse(
  ml_data$treatment == 1,
  1 / ps_clipped,
  1 / (1 - ps_clipped)
)

cat("\nIPW weights — Mean:", round(mean(ml_data$ipw_weight), 2),
    "| Max:", round(max(ml_data$ipw_weight), 2), "\n")

# ---- 6b: IPW Estimate of Average Treatment Effect ----
# Weighted mean outcome for treated - weighted mean for control
ipw_treated <- weighted.mean(
  ml_data$heart_disease[ml_data$treatment == 1],
  ml_data$ipw_weight[ml_data$treatment == 1]
)
ipw_control <- weighted.mean(
  ml_data$heart_disease[ml_data$treatment == 0],
  ml_data$ipw_weight[ml_data$treatment == 0]
)
ipw_ate <- ipw_treated - ipw_control

cat("\n--- IPW Causal Estimate (Average Treatment Effect) ---\n")
cat("Weighted heart disease rate — Smokers:", round(ipw_treated * 100, 2), "%\n")
cat("Weighted heart disease rate — Non-smokers:", round(ipw_control * 100, 2), "%\n")
cat("IPW ATE:", round(ipw_ate * 100, 2), "percentage points\n")
cat("Compare to naive:", round(naive_diff * 100, 2), "percentage points\n")
cat("Difference:", round((naive_diff - ipw_ate) * 100, 2),
    "pp — this is confounding bias removed by IPW\n")


# ---- 6c: Check Balance After IPW ----
balance_after <- purrr::map_dfr(balance_vars, function(var) {
  treated_wmean <- weighted.mean(ps_matrix[trt == 1, var],
                                 ml_data$ipw_weight[trt == 1])
  control_wmean <- weighted.mean(ps_matrix[trt == 0, var],
                                 ml_data$ipw_weight[trt == 0])
  # Same pooled SD as before weighting, so the two SMDs are comparable
  smd <- (treated_wmean - control_wmean) / pooled_sds[var]
  tibble(variable = var, smd_before = balance_before$smd[balance_before$variable == var],
         smd_after = round(smd, 3))
})

cat("\nBalance after IPW:\n")
print(as.data.frame(balance_after))

# ---- 6d: Balance Love Plot (Before vs After) ----
balance_long <- balance_after %>%
  tidyr::pivot_longer(c(smd_before, smd_after), names_to = "timing", values_to = "smd") %>%
  dplyr::mutate(timing = ifelse(timing == "smd_before", "Before IPW", "After IPW"))

p_love <- ggplot(balance_long, aes(x = abs(smd), y = variable, color = timing, shape = timing)) +
  geom_point(size = 3) +
  geom_vline(xintercept = 0.1, linetype = "dashed", color = "grey50") +
  scale_color_manual(values = c("Before IPW" = col_treat, "After IPW" = col_effect)) +
  labs(
    title    = "Love Plot — Covariate Balance Before and After IPW",
    subtitle = "Good IPW moves all points LEFT of the dashed line (SMD < 0.1).\nGreen = after weighting. Red = before. Smaller SMD = better balance.",
    x = "|Standardized Mean Difference|", y = NULL,
    color = NULL, shape = NULL
  ) +
  theme_ml

print(p_love)
ggsave(file.path(out_dir, "03_love_plot.png"), p_love,
       width = 10, height = 7, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 7: CAUSAL FOREST (grf)
# ============================================================ #
#
# WHAT IS A CAUSAL FOREST?
#   A modified Random Forest that estimates HETEROGENEOUS treatment
#   effects — how the causal effect VARIES across patients.
#
#   Regular prediction: "P(heart disease) = 12% for this patient"
#   Causal Forest:     "Smoking increases this patient's risk by 4%"
#
# HOW IS IT DIFFERENT FROM A REGULAR RANDOM FOREST?
#   Regular RF: splits to minimize prediction error on the outcome.
#   Causal Forest: splits to maximize DIFFERENCE in treatment effects
#     between the two child nodes. It finds subgroups where the
#     causal effect of smoking is different.
#
# THE OUTPUT:
#   For each patient, a CONDITIONAL AVERAGE TREATMENT EFFECT (CATE):
#     τ(x) = E[Y(1) - Y(0) | X = x]
#   "If this patient smoked vs didn't, how much would their
#    heart disease risk change?"
#
# KEY CONCEPT — HONESTY:
#   Causal Forests use "honest estimation": one subsample finds
#   the splits, another estimates the treatment effects in each leaf.
#   This prevents overfitting the treatment effect estimates.

# ---- 7a: Prepare Data for grf ----
# grf wants a numeric matrix X, binary treatment W, binary outcome Y
# X uses the SAME pre-treatment confounders (no mediators; see Section 1).
X_causal <- ps_matrix
W_causal <- ml_data$treatment
Y_causal <- ml_data$heart_disease

cat("\nCausal Forest data:", nrow(X_causal), "patients |",
    ncol(X_causal), "features\n")

# ---- 7b: Fit Causal Forest ----
set.seed(42)
cf_model <- grf::causal_forest(
  X          = X_causal,
  Y          = Y_causal,
  W          = W_causal,
  num.trees  = 2000,
  honesty    = TRUE,       # Honest splitting (prevents overfitting effects)
  seed       = 42
)

cat("Causal Forest trained: 2000 trees, honest estimation\n")

# ---- 7c: Average Treatment Effect (ATE) from Causal Forest ----
ate_estimate <- grf::average_treatment_effect(cf_model, target.sample = "all")

cat("\n--- Causal Forest ATE ---\n")
cat("ATE:", round(ate_estimate[1], 4),
    "± SE:", round(ate_estimate[2], 4), "\n")
cat("95% CI: [", round(ate_estimate[1] - 1.96 * ate_estimate[2], 4), ",",
    round(ate_estimate[1] + 1.96 * ate_estimate[2], 4), "]\n")
cat("Interpretation: Smoking increases heart disease risk by ~",
    round(ate_estimate[1] * 100, 1), " percentage points on average\n")


# ---- 7d: Individual Treatment Effects (CATE) ----
# Each patient gets a personalized causal effect estimate
cate_predictions <- predict(cf_model, estimate.variance = TRUE)
ml_data$cate    <- cate_predictions$predictions
ml_data$cate_se <- sqrt(cate_predictions$variance.estimates)

cat("\nCate distribution:\n")
cat("  Mean:", round(mean(ml_data$cate), 4), "\n")
cat("  SD:  ", round(sd(ml_data$cate), 4), "\n")
cat("  Min: ", round(min(ml_data$cate), 4),
    "| Max:", round(max(ml_data$cate), 4), "\n")


# ---- 7e: CATE Distribution ----
p_cate_dist <- ggplot(ml_data, aes(x = cate)) +
  geom_histogram(bins = 60, fill = col_effect, color = "white", alpha = 0.8) +
  geom_vline(xintercept = ate_estimate[1], linetype = "dashed",
             linewidth = 1, color = "black") +
  annotate("text", x = ate_estimate[1] + 0.005, y = Inf, vjust = 2,
           label = paste0("ATE = ", round(ate_estimate[1] * 100, 1), "pp"),
           fontface = "bold", size = 4) +
  labs(
    title    = "Distribution of Individual Causal Effects (CATE)",
    subtitle = "Each patient gets a personalized estimate of how much smoking\naffects THEIR heart disease risk. Spread = effect heterogeneity.\nDashed line = average treatment effect (ATE).",
    x = "Conditional Average Treatment Effect (CATE)",
    y = "Count"
  ) +
  theme_ml

print(p_cate_dist)
ggsave(file.path(out_dir, "04_cate_distribution.png"), p_cate_dist,
       width = 10, height = 6, dpi = 150, bg = "white")


# ---- 7f: CATE by Age ----
# Does the causal effect of smoking differ by age?
p_cate_age <- ggplot(ml_data, aes(x = age, y = cate)) +
  geom_point(alpha = 0.2, size = 0.8, color = "grey50") +
  geom_smooth(method = "loess", color = col_effect, linewidth = 1.2, se = TRUE) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey60") +
  labs(
    title    = "Causal Effect of Smoking by Age",
    subtitle = "Each dot = one patient's estimated causal effect. Green line = trend.\nAbove 0 = smoking increases risk for that patient.\nIf the line slopes up, smoking is more harmful for older patients.",
    x = "Age", y = "CATE (effect of smoking on heart disease risk)"
  ) +
  theme_ml

print(p_cate_age)
ggsave(file.path(out_dir, "05_cate_by_age.png"), p_cate_age,
       width = 10, height = 7, dpi = 150, bg = "white")


# ---- 7g: CATE by BMI ----
p_cate_bmi <- ggplot(ml_data, aes(x = bmi, y = cate)) +
  geom_point(alpha = 0.2, size = 0.8, color = "grey50") +
  geom_smooth(method = "loess", color = col_treat, linewidth = 1.2, se = TRUE) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey60") +
  labs(
    title    = "Causal Effect of Smoking by BMI",
    subtitle = "Does the harmful effect of smoking depend on body weight?\nIf the line is flat, the effect is the same regardless of BMI.",
    x = "BMI", y = "CATE (effect of smoking)"
  ) +
  theme_ml

print(p_cate_bmi)
ggsave(file.path(out_dir, "06_cate_by_bmi.png"), p_cate_bmi,
       width = 10, height = 7, dpi = 150, bg = "white")


# ---- 7g2: Did the forest find REAL heterogeneity? (calibration test) ----
# A causal forest will always output a different CATE for each patient, even
# if the true effect is identical for everyone (then the differences are pure
# noise). grf::test_calibration() checks this honestly:
#   - mean.forest.prediction ~ 1: the forest's AVERAGE effect is well calibrated.
#   - differential.forest.prediction ~ 1 (with a small p-value): the forest's
#     patient-to-patient VARIATION tracks real variation. A coefficient near 0
#     or a large p-value means the apparent heterogeneity is mostly noise.
cal_test <- grf::test_calibration(cf_model)
cat("\n--- Calibration test for heterogeneity ---\n")
print(cal_test)
diff_p <- cal_test["differential.forest.prediction", 4]
cat("Differential coefficient p-value:", round(diff_p, 4),
    if (diff_p < 0.05) "-> evidence of genuine heterogeneity\n"
    else "-> NO clear evidence of heterogeneity; treat the CATE spread as mostly noise\n")


# ---- 7h: Variable Importance for Treatment Effect Heterogeneity ----
# Which variables drive DIFFERENCES in the causal effect across patients?
# This is NOT the same as predictive importance — it's asking
# "what determines WHO is most affected by smoking?"
# Technically, grf's variable_importance() is a (depth-weighted) count of how
# often the forest SPLITS on each variable. It is a rough guide, not a causal
# or effect-size measure: correlated variables share the credit, and a
# variable can be split on often without truly changing the effect.
cf_vimp <- grf::variable_importance(cf_model)
vimp_df <- tibble(
  feature    = colnames(X_causal),
  importance = as.numeric(cf_vimp)
) %>%
  dplyr::arrange(dplyr::desc(importance)) %>%
  dplyr::slice_head(n = 15) %>%
  dplyr::mutate(feature = forcats::fct_inorder(feature))

p_vimp <- ggplot(vimp_df, aes(x = importance, y = forcats::fct_rev(feature))) +
  geom_col(fill = col_effect, width = 0.7) +
  labs(
    title    = "Variable Importance — What Drives Effect Heterogeneity?",
    subtitle = "NOT predictive importance. This shows which variables determine\nWHO is most affected by smoking. High = the forest\nsplits on this variable often (a rough guide, not an effect size).",
    x = "Importance (depth-weighted split frequency)", y = NULL
  ) +
  theme_ml

print(p_vimp)
ggsave(file.path(out_dir, "07_causal_variable_importance.png"), p_vimp,
       width = 10, height = 7, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 7B: DOUBLE / DEBIASED ML (DML), BY HAND
# ============================================================ #
#
# IDEA (the "partialling-out" recipe of Chernozhukov et al. 2018):
#   1. Use ML to predict the OUTCOME from confounders:  Y_hat = E[Y | X]
#   2. Use ML to predict the TREATMENT from confounders: W_hat = E[W | X]
#   3. Take residuals:   Y_res = Y - Y_hat    (what X cannot explain in Y)
#                        W_res = W - W_hat    (what X cannot explain in W)
#      The residual W_res is the part of smoking that is NOT explained by the
#      confounders — it behaves like a randomised nudge.
#   4. Regress Y_res on W_res. The slope is the causal effect.
#
# CROSS-FITTING (the "double/debiased" part): we never predict a patient with
#   a model that was trained on that same patient. Split the data into K
#   folds; for each fold, train on the OTHER folds and predict the held-out
#   fold. Otherwise the flexible ML models would overfit, and the overfitting
#   bias would leak into the effect estimate (the same leakage idea as
#   out-of-fold predictions in Script 12).
#
# CAVEAT: this "partially linear" version assumes ONE constant effect (a
#   single slope) and treats the binary outcome as a linear probability, so
#   it is a simple average-effect estimate. The causal forest above relaxes this.

K_dml     <- 5
set.seed(42)
dml_folds <- sample(rep(seq_len(K_dml), length.out = nrow(ml_data)))
Y_res <- numeric(nrow(ml_data))
W_res <- numeric(nrow(ml_data))

for (k in seq_len(K_dml)) {
  tr <- dml_folds != k   # train on the other folds
  te <- dml_folds == k   # predict the held-out fold
  # Learner 1: forest predicting the outcome from confounders
  rf_y <- grf::regression_forest(X_causal[tr, ], Y_causal[tr], num.trees = 500, seed = 42)
  # Learner 2: forest predicting treatment (smoking) from confounders
  rf_w <- grf::regression_forest(X_causal[tr, ], W_causal[tr], num.trees = 500, seed = 42)
  Y_res[te] <- Y_causal[te] - predict(rf_y, X_causal[te, ])$predictions
  W_res[te] <- W_causal[te] - predict(rf_w, X_causal[te, ])$predictions
}

# Final step: residual-on-residual slope, with a standard error based on the
# estimating equation's influence values (robust to heteroskedasticity).
dml_theta <- sum(W_res * Y_res) / sum(W_res^2)
dml_psi   <- W_res * (Y_res - dml_theta * W_res)
dml_se    <- sqrt(mean(dml_psi^2) / mean(W_res^2)^2 / nrow(ml_data))

cat("\n--- Double/Debiased ML (cross-fitted, partially linear) ---\n")
cat("DML ATE:", round(dml_theta, 4), "± SE:", round(dml_se, 4), "\n")
cat("95% CI: [", round(dml_theta - 1.96 * dml_se, 4), ",",
    round(dml_theta + 1.96 * dml_se, 4), "]\n")


# ============================================================ #
# SECTION 8: COMPARISON — NAIVE vs IPW vs DML vs CAUSAL FOREST
# ============================================================ #

estimates_df <- tibble(
  method   = c("Naive (unadjusted)", "IPW (weighted)", "Double ML", "Causal Forest"),
  ate      = c(naive_diff, ipw_ate, dml_theta, ate_estimate[1]),
  se       = c(NA, NA, dml_se, ate_estimate[2]),
  type     = c("Biased", "Adjusted", "Adjusted", "Adjusted")
)

estimates_df$method <- forcats::fct_inorder(estimates_df$method)

p_comparison <- ggplot(estimates_df, aes(x = ate * 100, y = method, fill = type)) +
  geom_col(width = 0.5) +
  # Horizontal 95% interval bars. geom_errorbarh() is deprecated; the modern
  # way is geom_errorbar(orientation = "y") with xmin/xmax.
  geom_errorbar(aes(xmin = (ate - 1.96 * se) * 100,
                    xmax = (ate + 1.96 * se) * 100),
                orientation = "y", width = 0.2, na.rm = TRUE) +
  geom_text(aes(label = paste0(round(ate * 100, 2), "pp")),
            hjust = -0.2, fontface = "bold", size = 4) +
  scale_fill_manual(values = c("Biased" = col_treat, "Adjusted" = col_effect)) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.2))) +
  labs(
    title    = "Causal Effect Estimates — Naive vs Adjusted",
    subtitle = "Naive = just compare group means (biased by confounders).\nIPW, Double ML and Causal Forest adjust for pre-treatment confounders\n(valid only if the assumptions in Section 1 hold).\nDifference between naive and adjusted = confounding bias.",
    x = "Average Treatment Effect (percentage points)",
    y = NULL, fill = NULL
  ) +
  theme_ml

print(p_comparison)
ggsave(file.path(out_dir, "08_estimate_comparison.png"), p_comparison,
       width = 11, height = 6, dpi = 150, bg = "white")


# ============================================================ #
# SECTION 9: SAVE RESULTS
# ============================================================ #

results_causal <- list(
  naive_ate    = naive_diff,
  ipw_ate      = ipw_ate,
  cf_ate       = ate_estimate,
  dml_ate      = c(estimate = dml_theta, se = dml_se),
  calibration  = cal_test,
  cate_summary = summary(ml_data$cate),
  balance      = balance_after,
  cf_vimp      = vimp_df
)

saveRDS(results_causal, file.path(out_dir, "results_causal_ml.rds"))
cat("\nResults saved to:", out_dir, "\n")


# ============================================================ #
# SECTION 10: SUMMARY & WHAT WE LEARNED
# ============================================================ #

cat("\n")
cat("=== CAUSAL ML — SUMMARY ===\n")
cat("Treatment: Current smoking vs Never smoking\n")
cat("Outcome: Heart disease\n")
cat("Naive ATE:         ", round(naive_diff * 100, 2), "pp\n")
cat("IPW ATE:           ", round(ipw_ate * 100, 2), "pp\n")
cat("Double ML ATE:     ", round(dml_theta * 100, 2), "pp ± ", round(dml_se * 100, 2), "\n")
cat("Causal Forest ATE: ", round(ate_estimate[1] * 100, 2), "pp ± ",
    round(ate_estimate[2] * 100, 2), "\n")

cat("\nWHAT WE LEARNED:\n")
cat("1.  PREDICTION ≠ CAUSATION. ML models predict outcomes but don't\n")
cat("    tell you what CAUSES them. Correlation ≠ causation.\n")
cat("2.  CONFOUNDERS bias naive comparisons. Smokers and non-smokers\n")
cat("    differ on age, income, education etc. The naive difference\n")
cat("    mixes the smoking effect with confounder effects.\n")
cat("3.  PROPENSITY SCORES model the probability of treatment given\n")
cat("    confounders. They're used for reweighting (IPW) to create\n")
cat("    balanced pseudo-populations.\n")
cat("4.  IPW (Inverse Probability Weighting) reweights patients so\n")
cat("    treated and control groups are comparable on confounders.\n")
cat("    The weighted difference = causal effect estimate.\n")
cat("5.  The LOVE PLOT checks balance: after IPW, all SMDs should\n")
cat("    be < 0.1, meaning confounders are balanced.\n")
cat("    SMD uses the POOLED SD of the two groups.\n")
cat("6.  CAUSAL FORESTS estimate HETEROGENEOUS effects: how the\n")
cat("    causal effect varies across patient subgroups. Not just\n")
cat("    'does smoking cause heart disease?' but 'for WHOM is it\n")
cat("    most harmful?'\n")
cat("7.  Causal Forest variable importance shows which features drive\n")
cat("    DIFFERENCES in the causal effect, not which features predict\n")
cat("    the outcome. These are fundamentally different questions.\n")
cat("8.  HONEST estimation in Causal Forests prevents overfitting:\n")
cat("    one subsample finds splits, another estimates effects.\n")
cat("9.  ADJUST ONLY FOR PRE-TREATMENT CONFOUNDERS. Mediators (blood\n")
cat("    pressure, cholesterol...) lie on the path from smoking to heart\n")
cat("    disease; adjusting for them hides part of the effect.\n")
cat("10. Causal claims rest on ASSUMPTIONS (no unmeasured confounding,\n")
cat("    positivity, consistency) that no algorithm can verify.\n")
cat("11. DOUBLE ML = cross-fitted ML for outcome and treatment, then a\n")
cat("    residual-on-residual regression (Section 7B).\n")
cat("12. Use test_calibration() before believing patient-level CATEs.\n")

cat("\nWHEN TO USE CAUSAL ML:\n")
cat("  IPW:           Simple treatment effect estimation, publications\n")
cat("  Causal Forest: When effects may vary across patients, personalized medicine\n")
cat("  Don't use:     When you only need prediction, not 'what if?' answers\n")

cat("\nHOW THIS CONNECTS TO OTHER SCRIPTS:\n")
cat("  - Scripts 01-06 (Prediction): Answer 'what will happen?'\n")
cat("    Causal ML answers 'what would happen IF we intervened?'\n")
cat("  - Script 03 (Random Forest): Causal Forest modifies the RF\n")
cat("    splitting criterion to maximize treatment effect differences.\n")
cat("  - Script 11 (Interpretation): SHAP explains predictions.\n")
cat("    CATE explains causal effects. Different questions.\n")
cat("===================================\n")

cat("\nScript 13 complete.\n")