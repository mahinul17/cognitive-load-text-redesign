# =============================================================================
# LoadLens - Run 2, part B: all statistical analyses
#
# Study 1 (RQ1)  Do intrinsic and extraneous load indices, computed from the text
#                alone, predict readers' effort and comprehension beyond surprisal,
#                word rarity, word length and text length?
# Study 2 (RQ2)  What does professional redesign change? (paired comparisons)
# Study 3 (RQ3)  Which load reductions account for the benefits of redesign?
# Study 4 (RQ4)  Do load effects depend on reader skill (expertise reversal)?
#
# Reads : data/processed/analysis_trials.csv, analysis_pairs.csv,
#         paragraph_features.csv, feature_dictionary.csv
# Writes: results/analysis_report.txt      everything, human-readable
#         results/tables/*.csv              one table per analysis
#
# Run (Windows):
#   & "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" code\analysis.R
# =============================================================================

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1) args[1] else "C:/loadlens"

# ---- packages (installed once, into the user library, no prompts) ----------
lib <- path.expand(Sys.getenv("R_LIBS_USER"))
if (!nzchar(lib)) lib <- file.path(path.expand("~"), "R", "library")
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(unique(c(lib, .libPaths())))
for (p in c("lme4", "lmerTest")) {
  if (!requireNamespace(p, quietly = TRUE)) {
    message("Installing R package '", p, "' (one time only, needs internet) ...")
    install.packages(p, lib = lib, repos = "https://cloud.r-project.org", quiet = TRUE,
                     type = if (.Platform$OS.type == "windows") "binary"
                            else getOption("pkgType"))
  }
}
suppressPackageStartupMessages({ library(lme4); library(lmerTest) })

# ---- output -----------------------------------------------------------------
res_dir <- file.path(ROOT, "results")
tab_dir <- file.path(res_dir, "tables")
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)
report_path <- file.path(res_dir, "analysis_report.txt")
report <- file(report_path, open = "wt")
sink(report, split = TRUE)

hr <- function(title) cat("\n", strrep("=", 78), "\n", title, "\n",
                          strrep("=", 78), "\n", sep = "")
sub <- function(title) cat("\n--- ", title, " ", strrep("-", max(0, 70 - nchar(title))),
                           "\n", sep = "")
z <- function(x) as.numeric(scale(x))
sdscale <- function(x) x / sd(x, na.rm = TRUE)          # scale without centring
fp <- function(p) ifelse(is.na(p), "NA", ifelse(p < .001, "<.001", sprintf("%.3f", p)))
stars <- function(p) ifelse(is.na(p), "", ifelse(p < .001, "***", ifelse(p < .01, "**",
                        ifelse(p < .05, "*", ""))))
save_tab <- function(df, name) write.csv(df, file.path(tab_dir, name), row.names = FALSE)

r2 <- function(m) {
  X <- model.matrix(m); b <- fixef(m)
  vf <- var(as.vector(X %*% b))
  vr <- sum(sapply(VarCorr(m), function(v) sum(diag(as.matrix(v)))))
  ve <- if (isGLMM(m)) pi^2 / 3 else sigma(m)^2
  c(marginal = vf / (vf + vr + ve), conditional = (vf + vr) / (vf + vr + ve))
}

coef_row <- function(m, term) {
  s <- summary(m)$coefficients
  if (!term %in% rownames(s)) return(c(estimate = NA, se = NA, lo = NA, hi = NA, p = NA))
  est <- s[term, 1]; se <- s[term, 2]; p <- s[term, ncol(s)]
  c(estimate = est, se = se, lo = est - 1.96 * se, hi = est + 1.96 * se, p = p)
}

fit_model <- function(formula, data, glmm = FALSE) {
  f <- as.formula(formula)
  suppressMessages(
    if (glmm) {
      glmer(f, data = data, family = binomial,
            control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
    } else {
      lmer(f, data = data, REML = FALSE, control = lmerControl(optimizer = "bobyqa"))
    })
}

fit_pairs <- function(formula, data) {
  m <- tryCatch(suppressMessages(
                  lmer(as.formula(paste(formula, "+ (1 | article_title)")), data = data,
                       REML = TRUE, control = lmerControl(optimizer = "bobyqa"))),
                error = function(e) NULL)
  if (is.null(m)) m <- lm(as.formula(formula), data = data)
  m
}

pair_coefs <- function(m, terms) {
  s <- summary(m)$coefficients
  do.call(rbind, lapply(terms, function(t) {
    if (!t %in% rownames(s)) return(NULL)
    est <- s[t, 1]; se <- s[t, 2]; p <- s[t, ncol(s)]
    data.frame(term = t, estimate = est, se = se, lo = est - 1.96 * se,
               hi = est + 1.96 * se, p = p)
  }))
}

# ---- data -------------------------------------------------------------------
proc <- file.path(ROOT, "data", "processed")
tr    <- read.csv(file.path(proc, "analysis_trials.csv"), stringsAsFactors = FALSE)
pairs <- read.csv(file.path(proc, "analysis_pairs.csv"), stringsAsFactors = FALSE)
feat  <- read.csv(file.path(proc, "paragraph_features.csv"), stringsAsFactors = FALSE)
dict  <- read.csv(file.path(proc, "feature_dictionary.csv"), stringsAsFactors = FALSE)

tr$icl     <- z(tr$intrinsic_index)
tr$ecl     <- z(tr$extraneous_index)
tr$surp    <- z(tr$mean_surprisal)
tr$rarity  <- z(tr$word_rarity)
tr$wlen    <- z(tr$mean_word_length)
tr$loglen  <- z(log(tr$n_words))
tr$pos     <- z(tr$position)
tr$skill_z <- z(tr$skill)

cat("LoadLens analysis report\n")
cat("generated:", format(Sys.time(), "%Y-%m-%d %H:%M"), "|", R.version.string,
    "| lme4", as.character(packageVersion("lme4")),
    "| lmerTest", as.character(packageVersion("lmerTest")), "\n")

# =============================================================================
hr("DESCRIPTIVES")
# =============================================================================
cat(sprintf("readers %d | readings %d | paragraph versions %d | paragraphs %d | articles %d\n",
            length(unique(tr$participant_id)), nrow(tr), length(unique(tr$version_id)),
            length(unique(tr$paragraph_uid)), length(unique(tr$article_title))))
desc <- do.call(rbind, lapply(c("Adv", "Ele"), function(l) {
  d <- tr[tr$difficulty_level == l, ]
  data.frame(level = l, readings = nrow(d),
             rt_ms_per_word = mean(exp(d$log_rt)),
             fp_ms_per_word = mean(exp(d$log_fp), na.rm = TRUE),
             regression_rate = mean(d$reg_rate, na.rm = TRUE),
             accuracy = mean(d$correct),
             words = mean(d$n_words))
}))
print(desc, digits = 4, row.names = FALSE)
save_tab(desc, "descriptives_by_level.csv")

sub("Correlations between the text predictors (paragraph-version level)")
pv <- unique(tr[, c("version_id", "intrinsic_index", "extraneous_index", "mean_surprisal",
                    "word_rarity", "mean_word_length", "n_words")])
pv$log_n_words <- log(pv$n_words); pv$n_words <- NULL
cm <- round(cor(pv[, -1], use = "pairwise.complete.obs"), 2)
print(cm)
save_tab(data.frame(variable = rownames(cm), cm, check.names = FALSE),
         "predictor_correlations.csv")

sub("Internal structure of the two load families (standardised alpha)")
alpha_std <- function(cols) {
  m <- sapply(cols, function(v) {
    d <- dict$direction[dict$feature == v]
    d * z(feat[[v]])
  })
  r <- cor(m, use = "pairwise.complete.obs")
  k <- ncol(r); rbar <- mean(r[upper.tri(r)])
  c(k = k, mean_r = rbar, alpha = k * rbar / (1 + (k - 1) * rbar))
}
fam_tab <- do.call(rbind, lapply(c("intrinsic", "extraneous"), function(f) {
  cols <- dict$feature[dict$family == f & dict$direction != 0]
  a <- alpha_std(cols)
  data.frame(family = f, k = a["k"], mean_inter_item_r = a["mean_r"], alpha = a["alpha"])
}))
print(fam_tab, digits = 3, row.names = FALSE)
cat("(Indices are formative composites; moderate alpha is expected and not required.)\n")
save_tab(fam_tab, "family_alpha.csv")
fc <- round(cor(feat[, dict$feature], use = "pairwise.complete.obs"), 2)
save_tab(data.frame(feature = rownames(fc), fc, check.names = FALSE), "feature_correlations.csv")

# =============================================================================
hr("STUDY 1 (RQ1): load indices vs. reading effort and comprehension")
# =============================================================================
cat("Mixed models, random intercepts for reader, article and paragraph version.\n")
cat("Baseline predictors: surprisal, word rarity, word length, log text length,\n")
cat("paragraph position. All predictors standardised (1 unit = 1 SD).\n")

RE1 <- "(1 | participant_id) + (1 | article_title) + (1 | version_id)"
BASE <- "surp + rarity + wlen + loglen + pos"
outcomes <- list(
  list(y = "log_rt",   label = "total reading time per word (log ms)", glmm = FALSE),
  list(y = "log_fp",   label = "first-pass time per word (log ms)",   glmm = FALSE),
  list(y = "reg_rate", label = "regression rate",                     glmm = FALSE),
  list(y = "correct",  label = "comprehension (logit)",               glmm = TRUE))

s1_coef <- list(); s1_cmp <- list()
for (o in outcomes) {
  d <- tr[complete.cases(tr[, c(o$y, "icl", "ecl", "surp", "rarity", "wlen", "loglen", "pos")]), ]
  m0 <- fit_model(paste(o$y, "~", BASE, "+", RE1), d, o$glmm)
  m1 <- fit_model(paste(o$y, "~", BASE, "+ icl + ecl +", RE1), d, o$glmm)
  a <- anova(m0, m1)
  chi <- a$Chisq[2]; df <- a$Df[2]; p <- a[2, ncol(a)]
  daic <- AIC(m1) - AIC(m0)
  r0 <- r2(m0); r1 <- r2(m1)

  sub(o$label)
  cat(sprintf("n = %d readings\n", nrow(d)))
  for (t in c("icl", "ecl", "surp", "rarity", "wlen", "loglen", "pos")) {
    cr <- coef_row(m1, t)
    cat(sprintf("  %-7s b = %+.4f  SE %.4f  95%% CI [%+.4f, %+.4f]  p %s %s\n",
                t, cr["estimate"], cr["se"], cr["lo"], cr["hi"], fp(cr["p"]), stars(cr["p"])))
    s1_coef[[length(s1_coef) + 1]] <- data.frame(outcome = o$y, term = t,
      estimate = cr["estimate"], se = cr["se"], lo = cr["lo"], hi = cr["hi"], p = cr["p"])
  }
  cat(sprintf("  adding ICL + ECL to the baseline: chi2(%d) = %.2f, p %s, dAIC = %.1f\n",
              df, chi, fp(p), daic))
  cat(sprintf("  marginal R2: baseline %.4f -> with load %.4f\n", r0[1], r1[1]))
  if (o$y == "log_rt") {
    for (t in c("icl", "ecl")) {
      b <- fixef(m1)[t]
      cat(sprintf("  1 SD more %s -> reading time x %.3f (%+.1f%%)\n",
                  toupper(t), exp(b), 100 * (exp(b) - 1)))
    }
  }
  if (o$glmm) {
    for (t in c("icl", "ecl")) {
      b <- fixef(m1)[t]
      cat(sprintf("  1 SD more %s -> odds of a correct answer x %.3f\n", toupper(t), exp(b)))
    }
  }
  s1_cmp[[length(s1_cmp) + 1]] <- data.frame(outcome = o$y, n = nrow(d), chisq = chi,
    df = df, p = p, delta_aic = daic, r2m_base = r0[1], r2m_full = r1[1],
    r2c_full = r1[2])
}
s1_coef <- do.call(rbind, s1_coef); s1_cmp <- do.call(rbind, s1_cmp)
save_tab(s1_coef, "study1_coefficients.csv"); save_tab(s1_cmp, "study1_model_comparison.csv")

sub("Robustness: by-reader random slopes for ICL and ECL (reading time)")
d <- tr[complete.cases(tr[, c("log_rt", "icl", "ecl", "surp", "rarity", "wlen", "loglen", "pos")]), ]
m_rs <- tryCatch(
  fit_model(paste("log_rt ~", BASE, "+ icl + ecl + (1 + icl + ecl || participant_id)",
                  "+ (1 | article_title) + (1 | version_id)"), d),
  error = function(e) NULL)
if (is.null(m_rs)) {
  cat("  model with random slopes did not converge; intercept-only results stand\n")
} else {
  for (t in c("icl", "ecl")) {
    cr <- coef_row(m_rs, t)
    cat(sprintf("  %-4s b = %+.4f  95%% CI [%+.4f, %+.4f]  p %s\n", t, cr["estimate"],
                cr["lo"], cr["hi"], fp(cr["p"])))
  }
  if (isSingular(m_rs)) cat("  (fit is singular: some slope variances are ~0)\n")
}

sub("Robustness: controlling for version (Adv/Ele) as well")
for (o in outcomes[c(1, 4)]) {
  d <- tr[complete.cases(tr[, c(o$y, "icl", "ecl", "surp", "rarity", "wlen", "loglen", "pos")]), ]
  m <- fit_model(paste(o$y, "~", BASE, "+ icl + ecl + ele +", RE1), d, o$glmm)
  for (t in c("icl", "ecl")) {
    cr <- coef_row(m, t)
    cat(sprintf("  %-9s %-4s b = %+.4f  95%% CI [%+.4f, %+.4f]  p %s\n", o$y, t,
                cr["estimate"], cr["lo"], cr["hi"], fp(cr["p"])))
  }
}

# =============================================================================
hr("STUDY 2 (RQ2): what professional redesign changes")
# =============================================================================
adv <- feat[feat$difficulty_level == "Adv", ]
ele <- feat[feat$difficulty_level == "Ele", ]
mm <- merge(adv, ele, by = "paragraph_uid", suffixes = c(".adv", ".ele"))
vars <- c("intrinsic_index", "extraneous_index", "n_tokens", "n_concepts", "n_sentences",
          dict$feature)
fam_of <- function(v) {
  if (v %in% dict$feature) dict$family[dict$feature == v]
  else if (v %in% c("intrinsic_index", "extraneous_index")) "index" else "quantity"
}
s2 <- do.call(rbind, lapply(vars, function(v) {
  a <- mm[[paste0(v, ".adv")]]; e <- mm[[paste0(v, ".ele")]]
  ok <- complete.cases(a, e); a <- a[ok]; e <- e[ok]; d <- a - e; n <- length(d)
  tt <- if (sd(d) > 0) t.test(a, e, paired = TRUE)
        else list(conf.int = c(mean(d), mean(d)), p.value = NA)
  g <- if (sd(d) > 0) mean(d) / sd(d) * (1 - 3 / (4 * n - 5)) else NA
  pct <- if (grepl("index", v)) NA else 100 * mean(d) / mean(a)
  data.frame(variable = v, family = fam_of(v), n_pairs = n, original = mean(a),
             redesigned = mean(e), difference = mean(d), lo = tt$conf.int[1],
             hi = tt$conf.int[2], pct_of_original = pct, hedges_g = g, p = tt$p.value)
}))
s2$p_holm <- p.adjust(s2$p, method = "holm")
cat("Original minus redesigned, paired over paragraphs (positive = original has more).\n")
cat("Holm correction across all rows.\n\n")
for (i in seq_len(nrow(s2))) {
  r <- s2[i, ]
  cat(sprintf("  %-26s %-10s orig %8.3f  redesign %8.3f  diff %+8.3f [%+.3f, %+.3f]  g %+.2f  p_holm %s %s\n",
              r$variable, r$family, r$original, r$redesigned, r$difference, r$lo, r$hi,
              r$hedges_g, fp(r$p_holm), stars(r$p_holm)))
}
save_tab(s2, "study2_paired_changes.csv")

removed <- 100 * (1 - sum(mm$n_concepts.ele) / sum(mm$n_concepts.adv))
fewer <- 100 * mean(mm$n_concepts.ele < mm$n_concepts.adv)
words_removed <- 100 * (1 - sum(mm$n_tokens.ele) / sum(mm$n_tokens.adv))
cat(sprintf("\n  concepts removed overall: %.1f%% | words removed: %.1f%% | paragraphs losing concepts: %.1f%%\n",
            removed, words_removed, fewer))
ecl_share <- mean(mm$extraneous_index.adv > mm$extraneous_index.ele) * 100
icl_share <- mean(mm$intrinsic_index.adv > mm$intrinsic_index.ele) * 100
cat(sprintf("  paragraphs where redesign lowered ECL: %.1f%% | lowered ICL: %.1f%%\n",
            ecl_share, icl_share))

# =============================================================================
hr("STUDY 3 (RQ3): which load reductions account for the benefit of redesign")
# =============================================================================
cat("(a) Decomposition. Effect of redesign (Elementary vs Advanced) on reading time\n")
cat("    and comprehension, before and after adding the load indices. The share of\n")
cat("    the redesign effect that disappears is the share the indices account for.\n")
cat("    Comprehension uses a linear probability model here so that coefficients are\n")
cat("    comparable across nested models (logit coefficients are not).\n")

RE3 <- "(1 | participant_id) + (1 | article_title) + (1 | paragraph_uid)"
specs <- c("M0 redesign only"               = "ele",
           "M1 + extraneous (ECL)"          = "ele + ecl",
           "M2 + intrinsic (ICL)"           = "ele + icl",
           "M3 + ECL + ICL"                 = "ele + ecl + icl",
           "M4 + ECL + ICL + lexical"       = "ele + ecl + icl + surp + rarity + wlen")
s3a <- list()
for (y in c("log_rt", "correct")) {
  d <- tr[complete.cases(tr[, c(y, "ele", "icl", "ecl", "surp", "rarity", "wlen")]), ]
  sub(if (y == "log_rt") "reading time per word" else "comprehension (proportion correct)")
  b0 <- NA; p0 <- NA
  for (nm in names(specs)) {
    m <- fit_model(paste(y, "~", specs[[nm]], "+", RE3), d)
    cr <- coef_row(m, "ele")
    if (is.na(b0)) { b0 <- cr["estimate"]; p0 <- cr["p"] }
    share <- 100 * (1 - cr["estimate"] / b0)
    extra <- if (y == "log_rt") sprintf("(%+.1f%% time)", 100 * (exp(cr["estimate"]) - 1))
             else sprintf("(%+.1f points)", 100 * cr["estimate"])
    shown <- if (nm == names(specs)[1]) "  --" else if (share >= 100) "fully (>=100%)"
             else sprintf("%5.1f%%", share)
    cat(sprintf("  %-26s redesign b = %+.4f %s  p %s  accounted for: %s\n", nm,
                cr["estimate"], extra, fp(cr["p"]), shown))
    s3a[[length(s3a) + 1]] <- data.frame(outcome = y, model = nm, b_redesign = cr["estimate"],
      se = cr["se"], p = cr["p"], share_accounted_pct = share)
  }
  if (!is.na(p0) && p0 >= .05)
    cat("  NOTE: the total redesign effect is not significant, so shares are not interpretable.\n")
}
save_tab(do.call(rbind, s3a), "study3_decomposition.csv")

cat("\n(b) Change-score models over paragraph pairs. Outcome = benefit of redesign\n")
cat("    (faster reading; higher accuracy). Predictors = how much each quantity was\n")
cat("    reduced, in SD units (not centred, so the intercept is the benefit that no\n")
cat("    measured change accounts for). Random intercept for article.\n")
P <- pairs
P$rt_benefit   <- P$d_log_rt                 # Adv - Ele: positive = redesign faster
P$acc_benefit  <- -P$d_accuracy              # positive = redesign more accurate
P$ecl_red      <- sdscale(P$d_extraneous_index)
P$icl_red      <- sdscale(P$d_intrinsic_index)
P$surp_red     <- sdscale(P$d_mean_surprisal)
P$rarity_red   <- sdscale(P$d_word_rarity)
P$wlen_red     <- sdscale(P$d_mean_word_length)
P$len_red      <- sdscale(P$d_log_n_words)
terms <- c("(Intercept)", "ecl_red", "icl_red", "surp_red", "rarity_red", "wlen_red", "len_red")
s3b <- list()
for (y in c("rt_benefit", "acc_benefit")) {
  m <- fit_pairs(paste(y, "~ ecl_red + icl_red + surp_red + rarity_red + wlen_red + len_red"), P)
  ct <- pair_coefs(m, terms); ct$outcome <- y
  sub(paste(y, "(", nrow(P), "paragraph pairs )"))
  for (i in seq_len(nrow(ct))) {
    cat(sprintf("  %-12s b = %+.4f  95%% CI [%+.4f, %+.4f]  p %s %s\n", ct$term[i],
                ct$estimate[i], ct$lo[i], ct$hi[i], fp(ct$p[i]), stars(ct$p[i])))
  }
  cat(sprintf("  mean benefit: %+.4f | model: %s\n", mean(P[[y]]), class(m)[1]))
  s3b[[length(s3b) + 1]] <- ct
}
save_tab(do.call(rbind, s3b), "study3_change_scores.csv")

cat("\n(c) Which specific changes matter? Each feature's reduction entered on its own,\n")
cat("    with the lexical changes as controls. Holm correction within each outcome.\n")
s3c <- list()
for (y in c("rt_benefit", "acc_benefit")) {
  rows <- lapply(seq_len(nrow(dict)), function(i) {
    f <- dict$feature[i]; dir <- dict$direction[i]
    dcol <- paste0("d_", f)
    if (!dcol %in% names(P)) return(NULL)
    s <- if (dir == 0) 1 else dir
    P$red_f <- sdscale(s * P[[dcol]])
    m <- fit_pairs(paste(y, "~ red_f + surp_red + rarity_red + wlen_red + len_red"), P)
    ct <- pair_coefs(m, "red_f")
    if (is.null(ct)) return(NULL)
    data.frame(outcome = y, feature = f, family = dict$family[i],
               reduction_means = if (dir == 0) "decrease" else "load reduced",
               estimate = ct$estimate, lo = ct$lo, hi = ct$hi, p = ct$p)
  })
  tab <- do.call(rbind, rows); tab$p_holm <- p.adjust(tab$p, method = "holm")
  tab <- tab[order(tab$p), ]
  sub(y)
  for (i in seq_len(nrow(tab))) {
    cat(sprintf("  %-26s %-10s b = %+.4f [%+.4f, %+.4f]  p %s  p_holm %s %s\n",
                tab$feature[i], tab$family[i], tab$estimate[i], tab$lo[i], tab$hi[i],
                fp(tab$p[i]), fp(tab$p_holm[i]), stars(tab$p_holm[i])))
  }
  s3c[[length(s3c) + 1]] <- tab
}
save_tab(do.call(rbind, s3c), "study3_feature_changes.csv")

# =============================================================================
hr("STUDY 4 (RQ4): do load effects depend on reader skill?")
# =============================================================================
cat("Reader skill = the reader's comprehension accuracy on the OTHER half of their\n")
cat("articles (split-half by article), so skill never contains the answer it predicts.\n")
cat("A negative ICLxskill or ECLxskill interaction on reading time means load slows\n")
cat("weaker readers more (the pattern the expertise reversal effect predicts).\n")
s4 <- list()
for (o in outcomes[c(1, 4)]) {
  d <- tr[complete.cases(tr[, c(o$y, "icl", "ecl", "skill_z", "surp", "rarity", "wlen",
                                "loglen", "pos")]), ]
  m <- fit_model(paste(o$y, "~ (icl + ecl) * skill_z +", BASE, "+", RE1), d, o$glmm)
  sub(o$label)
  for (t in c("icl", "ecl", "skill_z", "icl:skill_z", "ecl:skill_z")) {
    cr <- coef_row(m, t)
    cat(sprintf("  %-12s b = %+.4f  95%% CI [%+.4f, %+.4f]  p %s %s\n", t, cr["estimate"],
                cr["lo"], cr["hi"], fp(cr["p"]), stars(cr["p"])))
    s4[[length(s4) + 1]] <- data.frame(outcome = o$y, term = t, estimate = cr["estimate"],
      se = cr["se"], lo = cr["lo"], hi = cr["hi"], p = cr["p"])
  }
  fe <- fixef(m)
  for (t in c("icl", "ecl")) {
    it <- paste0(t, ":skill_z")
    cat(sprintf("  simple slope of %s: weaker readers (-1 SD) %+.4f | stronger (+1 SD) %+.4f\n",
                toupper(t), fe[t] - fe[it], fe[t] + fe[it]))
  }
}
save_tab(do.call(rbind, s4), "study4_skill_moderation.csv")

# =============================================================================
hr("KEY NUMBERS (for the abstract)")
# =============================================================================
g <- function(o, t) s1_coef[s1_coef$outcome == o & s1_coef$term == t, ]
cmp <- function(o) s1_cmp[s1_cmp$outcome == o, ]
cat(sprintf("RT:  ECL b = %+.4f (p %s), ICL b = %+.4f (p %s); load adds chi2(2) = %.1f, p %s\n",
            g("log_rt", "ecl")$estimate, fp(g("log_rt", "ecl")$p),
            g("log_rt", "icl")$estimate, fp(g("log_rt", "icl")$p),
            cmp("log_rt")$chisq, fp(cmp("log_rt")$p)))
cat(sprintf("ACC: ECL b = %+.4f (p %s), ICL b = %+.4f (p %s); load adds chi2(2) = %.1f, p %s\n",
            g("correct", "ecl")$estimate, fp(g("correct", "ecl")$p),
            g("correct", "icl")$estimate, fp(g("correct", "icl")$p),
            cmp("correct")$chisq, fp(cmp("correct")$p)))
e <- s2[s2$variable == "extraneous_index", ]; i <- s2[s2$variable == "intrinsic_index", ]
cat(sprintf("Redesign lowered ECL g = %+.2f and ICL g = %+.2f; removed %.1f%% of concepts\n",
            e$hedges_g, i$hedges_g, removed))
dec <- do.call(rbind, s3a)
for (y in c("log_rt", "correct")) {
  r <- dec[dec$outcome == y & dec$model == "M3 + ECL + ICL", ]
  cat(sprintf("Share of the redesign effect on %s accounted for by ECL + ICL: %s\n", y,
              if (r$share_accounted_pct >= 100) "fully (>=100%)"
              else sprintf("%.1f%%", r$share_accounted_pct)))
}
cat("\nDONE. Report saved to results/analysis_report.txt\n")

sink()
close(report)
