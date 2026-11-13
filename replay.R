# Regenerate the S1 Dataset of PMC13048442 in R, without Python.
#
# The paper says its statistics were run in R (lavaan, psych, nlme) and Mplus. Ordinary R code
# (set.seed(42); rnorm(...)) does not produce this dataset: the stream is NumPy's legacy
# RandomState. R can reproduce it by imitating NumPy step by step:
#   1. np.random.seed(42) initialises the same Mersenne Twister that R uses, but with
#      init_genrand(42); R's set.seed() scrambles the seed first. We load init_genrand(42) into
#      .Random.seed and read the raw 32-bit outputs with runif().
#   2. random_sample() joins two outputs into one 53-bit double; legacy normal() is the polar
#      Box-Muller method with a cached second value; randint(lo, hi) is masked rejection on single
#      32-bit outputs; choice(options, n, p) is findInterval() on the cumulative probabilities.
#
# Run:  Rscript replay.R     (base R only; exits non-zero if any cell fails to reproduce)

d <- read.csv("technostress_s1.csv", encoding = "UTF-8", colClasses = "character")
N <- 605; N2 <- 28; K2 <- 37

# --- 1. NumPy's MT19937 state for seed 42, loaded into R ---------------------------------------
mul32 <- function(a, x) {          # (a * x) mod 2^32 in exact double arithmetic
  ah <- a %/% 65536; al <- a %% 65536
  ((al * x) %% 2^32 + ((ah * x) %% 65536) * 65536) %% 2^32
}
init_genrand <- function(s) {
  mt <- numeric(624); mt[1] <- s
  for (i in 2:624) {
    x <- mt[i - 1]
    x <- x - x %% 4 + bitwXor(as.integer(x %% 4), as.integer(x %/% 2^30))   # x ^ (x >> 30)
    mt[i] <- (mul32(1812433253, x) + (i - 1)) %% 2^32
  }
  mt
}
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
set.seed(1)                                             # creates .Random.seed with the right kind code
mt <- init_genrand(42)
.Random.seed <- c(.Random.seed[1], 624L, as.integer(ifelse(mt >= 2^31, mt - 2^32, mt)))   # mti = 624
NW <- 70000
W <- round(runif(NW) * 2^32)        # the raw 32-bit outputs of np.random.seed(42), in order
pos <- 1L                           # next unread word
cache <- NULL                       # legacy gauss cache

# --- 2. NumPy's primitives on top of the word stream ---------------------------------------------
u53 <- function(n) {                # random_sample(n)
  i <- pos + 2L * (seq_len(n) - 1L)
  pos <<- pos + 2L * n
  (floor(W[i] / 32) * 67108864 + floor(W[i + 1L] / 64)) / 9007199254740992
}
gauss <- function() {               # legacy polar Box-Muller with a cached second value
  if (!is.null(cache)) { g <- cache; cache <<- NULL; return(g) }
  repeat {
    x1 <- 2 * u53(1) - 1; x2 <- 2 * u53(1) - 1
    r2 <- x1 * x1 + x2 * x2
    if (r2 < 1 && r2 != 0) break
  }
  f <- sqrt(-2 * log(r2) / r2)
  cache <<- f * x1
  f * x2
}
np_normal <- function(mean, sd, n) mean + sd * vapply(seq_len(n), function(i) gauss(), 0)
np_randint <- function(lo, hi, n) { # randint(lo, hi, n): mask = next 2^k - 1 >= hi - lo - 1
  rng <- hi - lo - 1; m <- 2^ceiling(log2(rng + 1))
  v <- numeric(n)
  for (k in seq_len(n)) {
    repeat { w <- W[pos] %% m; pos <<- pos + 1L; if (w <= rng) break }
    v[k] <- lo + w
  }
  v
}
np_choice <- function(options, n, p) {
  cdf <- cumsum(p); cdf <- cdf / cdf[length(cdf)]
  options[findInterval(u53(n), cdf) + 1L]
}

# --- 3. the recipe ---------------------------------------------------------------------------------
items <- rbind(
  data.frame(col = sprintf("T%02d", 1:10),   mean = 3.0, sd = 1.0, hi = 5),
  data.frame(col = sprintf("IR%02d", 1:6),   mean = 3.5, sd = 0.9, hi = 5),
  data.frame(col = sprintf("SS%02d", 1:4),   mean = 4.0, sd = 1.2, hi = 7),
  data.frame(col = sprintf("RO%02d", 1:2),   mean = 3.2, sd = 1.0, hi = 5),
  data.frame(col = sprintf("DL%02d", 1:3),   mean = 3.8, sd = 0.8, hi = 5),
  data.frame(col = sprintf("PSC%02d", 1:4),  mean = 3.5, sd = 0.9, hi = 5))
w1 <- d[seq_len(N), ]; w2 <- d[N + seq_len(N2), ]
tally <- c(item = 0, demographic = 0, cobot = 0, wave2 = 0)

for (k in seq_len(nrow(items))) {
  g <- pmin(pmax(round(np_normal(items$mean[k], items$sd[k], N)), 1), items$hi[k])
  tally["item"] <- tally["item"] + sum(as.numeric(w1[[items$col[k]]]) == g)
}
age <- c("18-24", "25-34", "35-44", "45-54", "55-64")[(np_randint(0, 40, N) + 5) %/% 10 + 1]
tally["demographic"] <- sum(w1$Age == age)
choices <- list(
  Gender  = list(c("Female", "Male", "Other"), c(0.35, 0.60, 0.05)),
  JobRole = list(c("Operator", "Technician", "Line Leader", "Engineer"), c(0.40, 0.25, 0.20, 0.15)),
  Tenure  = list(c("<6 mo", "6–11 mo", "1–3 yr", "3–5 yr", ">5 yr"), c(0.10, 0.15, 0.30, 0.25, 0.20)),
  Shift   = list(c("Day", "Evening", "Night", "Rotating"), c(0.50, 0.15, 0.15, 0.20)))
for (nm in names(choices)) {
  g <- np_choice(choices[[nm]][[1]], N, choices[[nm]][[2]])
  tally["demographic"] <- tally["demographic"] + sum(w1[[nm]] == g)
}
tally["cobot"] <- sum(as.numeric(w1$CobotExposure) == np_randint(0, 7, N))

pos <- 1L                                                # np.random.seed(42) again
v <- matrix(np_randint(1, 6, N2 * K2), nrow = N2, ncol = K2, byrow = TRUE)
for (j in seq_len(K2)) tally["wave2"] <- tally["wave2"] + sum(as.numeric(w2[[paste0("V", j)]]) == v[, j])
stopifnot(pos < NW)

n <- c(item = 29 * N, demographic = 5 * N, cobot = N, wave2 = N2 * K2)
labels <- c(item = "Wave-1 item cells (clip(round(normal)))", demographic = "Age, Gender, JobRole, Tenure, Shift",
            cobot = "CobotExposure", wave2 = "Wave-2 V1-V37")
for (k in names(n)) cat(sprintf("%s: %d of %d cells reproduced\n", labels[k], tally[k], n[k]))
cat(sprintf("\n%d of %d published cells reproduced exactly (Participant_ID not claimed).\n", sum(tally), sum(n)))
quit(status = if (sum(tally) == sum(n)) 0 else 1)
