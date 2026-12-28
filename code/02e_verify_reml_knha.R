args <- commandArgs(trailingOnly=TRUE)
df <- read.csv(args[1], stringsAsFactors=FALSE)
out <- list(r_version = R.version.string, models = list())
for (g in unique(df$key)) {
  sub <- df[df$key == g & is.finite(df$rho) & df$n >= 10, ]
  k <- nrow(sub)
  if (k < 2) next
  z <- atanh(pmin(pmax(sub$rho, -0.999999), 0.999999))
  v <- 1 / (sub$n - 3)
  w_fe <- 1 / v
  z_fe <- sum(w_fe * z) / sum(w_fe)
  s2_typ <- (k - 1) * sum(w_fe) / (sum(w_fe)^2 - sum(w_fe^2))
  neg_ll <- function(t2) {
    vi <- v + t2; wi <- 1 / vi; sw <- sum(wi); mu <- sum(wi * z) / sw
    0.5 * (sum(log(vi)) + log(sw) + sum(wi * (z - mu)^2))
  }
  max_t2 <- max(10 * var(z), 2.0)
  opt <- optimize(neg_ll, interval=c(0, max_t2), tol=1e-13)
  t2 <- if (opt$objective < neg_ll(0)) opt$minimum else 0
  if (t2 < 1e-10) t2 <- 0
  w_re <- 1 / (v + t2)
  z_re <- sum(w_re * z) / sum(w_re)
  v_re <- 1 / sum(w_re)
  q_kh <- sum(w_re * (z - z_re)^2) / (k - 1)
  se_kh <- sqrt(max(q_kh, 1e-12) * v_re)
  tc <- qt(0.975, df=k-1)
  p_kh <- 2 * pt(abs(z_re) / se_kh, df=k-1, lower.tail=FALSE)
  i2 <- if ((t2 + s2_typ) > 0) 100 * t2 / (t2 + s2_typ) else 0
  out$models[[g]] <- list(
    pooled_rho = tanh(z_re), ci_lo = tanh(z_re - tc * se_kh), ci_hi = tanh(z_re + tc * se_kh),
    p_knha = p_kh, tau2 = t2, I2_pct = i2
  )
}
cat(jsonlite::toJSON(out, auto_unbox=TRUE, digits=12))
