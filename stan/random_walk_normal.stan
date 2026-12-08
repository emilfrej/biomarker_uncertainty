//Naive baseline: Gaussian random walk on one patient's normalised PSA. The Stan User's Guide's AR(1) (time-series chapter)
//with slope 1 and no intercept, the step SD scaled by sqrt(days between readings) for unequal spacing (Brownian motion).
//Fitted to the known readings; each future reading is forecast as normal around the last known one, SD sigma * sqrt(days since)
data {
  int<lower=2> n_obs;  //known readings
  vector[n_obs] t;  //days, strictly increasing
  vector[n_obs] y;
  int<lower=0> n_future;  //readings to forecast
  vector[n_future] t_future;
  vector[n_future] y_future;
}
parameters {
  real<lower=0> sigma;  //step SD per sqrt(day)
}
model {
  sigma ~ normal(0, 1);  //half-normal; Zhang's first 5 readings: |step| / sqrt(days) median 0.09, max 0.65
  y[2:n_obs] ~ normal(y[1:(n_obs - 1)], sigma * sqrt(t[2:n_obs] - t[1:(n_obs - 1)]));
}
generated quantities {
  vector[n_future] log_lik;
  for (k in 1:n_future) {
    log_lik[k] = normal_lpdf(y_future[k] | y[n_obs], sigma * sqrt(t_future[k] - t[n_obs]));
  }
}
