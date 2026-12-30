# Trial-level mixed models requested by Reviewer 7 (comment 2), ICEEICT 2027 paper 2312.
# Does the association of the indices survive question and reader effects?
# Input : data/analysis_trials.csv (9,692 readings) and iceeict2027/data/reading_question_ids.csv
# Output: iceeict2027/results/mixed_models.csv, mixed_models.txt
# Run from the repository root:  Rscript iceeict2027/mixed_models.R
suppressPackageStartupMessages(library(lme4))
if (!exists("ROOT")) ROOT <- "."
d <- read.csv(file.path(ROOT, "data/analysis_trials.csv"))
q <- read.csv(file.path(ROOT, "iceeict2027/data/reading_question_ids.csv"))
d <- merge(d, q, by = c("participant_id", "version_id")); stopifnot(nrow(d) == 9692)
d$log_n_words <- log(d$n_words)

# predictors standardised over the 324 versions (1 unit = 1 SD between versions)
v <- d[!duplicated(d$version_id), ]
zs <- function(x) (d[[x]] - mean(v[[x]])) / sd(v[[x]])
d$cdi <- zs("intrinsic_index"); d$pri <- zs("extraneous_index")
d$surp <- zs("mean_surprisal"); d$rar <- zs("word_rarity"); d$wl <- zs("mean_word_length"); d$ln <- zs("log_n_words")
base <- "surp + rar + wl + ln + ele"
reQ  <- "(1|participant_id) + (1|article_title) + (1|paragraph_uid) + (1|question_uid) + (1|version_id)"
reNQ <- "(1|participant_id) + (1|article_title) + (1|paragraph_uid) + (1|version_id)"
ctl  <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
fitg <- function(fx, re) glmer(as.formula(paste("correct ~", fx, "+", re)), d, family = binomial, control = ctl)
fitl <- function(fx, re, y = "log_rt") lmer(as.formula(paste(y, "~", fx, "+", re)), d, REML = FALSE)

out <- file.path(ROOT, "iceeict2027/results"); dir.create(out, showWarnings = FALSE)
rows <- list()
rep1 <- function(m, m0, outcome, label) {
  s <- summary(m)$coefficients; lr <- anova(m0, m)
  for (k in c("cdi", "pri")) rows[[length(rows) + 1]] <<- data.frame(
    outcome = outcome, model = label, term = k, b = s[k, 1], se = s[k, 2],
    lo = s[k, 1] - 1.96 * s[k, 2], hi = s[k, 1] + 1.96 * s[k, 2],
    p = 2 * pnorm(-abs(s[k, 1] / s[k, 2])), LR_chi2_2df = lr$Chisq[2], LR_p = lr$`Pr(>Chisq)`[2],
    singular = isSingular(m), conv = paste(m@optinfo$conv$lme4$messages, collapse = ";"))
  m
}
g1 <- rep1(fitg(paste("cdi + pri +", base), reQ),  fitg(base, reQ),  "correct (logit)", "reader + question")
g0 <- rep1(fitg(paste("cdi + pri +", base), reNQ), fitg(base, reNQ), "correct (logit)", "reader, no question")
l1 <- rep1(fitl(paste("cdi + pri +", base), reNQ), fitl(base, reNQ), "log reading time", "reader")
res <- do.call(rbind, rows); write.csv(res, file.path(out, "mixed_models.csv"), row.names = FALSE)
sink(file.path(out, "mixed_models.txt")); cat(R.version.string, "| lme4", as.character(packageVersion("lme4")), "\n")
print(res); for (m in list(g1, g0, l1)) print(summary(m), correlation = FALSE); sink()
print(res); print(VarCorr(g1)); print(VarCorr(l1)); print(exp(res$b[1:2])); print(exp(cbind(res$lo, res$hi)[1:2, ]))
