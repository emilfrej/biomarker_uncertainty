functions {
  vector dpop_dt(real t, vector state, array[] real theta, data real K, int D){

    // setup params for the ode
    //clamp to avoid overflow which results in Nans being propogated
    real S  = exp(fmin(state[1], 10));  //state is log(S), log(R)
    real R  = exp(fmin(state[2], 10));
    real rS = theta[1];
    real d  = theta[2];  //dS = dR (both turnover * rS), passed once so the ODE solve carries one set of sensitivities for it
    real dD = theta[3];
    real rR = theta[4];

    vector[2] dy_dt;
    dy_dt[1] = rS * (1 - (S + R) / K) * (1 - dD * D) - d;
    dy_dt[2] = rR * (1 - (S + R) / K) - d;
    return dy_dt;
  }
}

data {
  //n_patients
  int<lower = 0> n_patients;

  //all patients' segments, outputs and readings are concatenated, patient after patient. The idx arrays point into the concatenated arrays

  //treatment segment info.
  int<lower=0> n_segments;
  array[n_segments] int<lower=0> starting_segment_times;
  array[n_segments] int<lower=0> end_segment_times;
  array[n_segments] int<lower=0> treatment_indicator;
  int<lower=1> n_out; // number of outputs is not the same as number of obs since some visits dont have PSA measurements
  array[n_out] real output_times;
  array[n_segments] int<lower=1, upper=n_out> segment_from_idx;
  array[n_segments] int<lower=1, upper=n_out> segment_to_idx;

  // actual data
  int<lower=0> n_obs;
  array[n_obs] real PSA_norm;
  array[n_obs] int<lower=1, upper=n_out> obs_idx; //which ode state each PSA reading is compared with

  //patient p's segments are seg_start[p]:seg_end[p], its readings obs_start[p]:obs_end[p]
  array[n_patients] int<lower=1, upper=n_segments> seg_start;
  array[n_patients] int<lower=1, upper=n_segments> seg_end;
  array[n_patients] int<lower=1, upper=n_obs> obs_start;
  array[n_patients] int<lower=1, upper=n_obs> obs_end;

  //params for priors
  vector[2] cost_prior;
  vector[2] u_prior;
  vector[2] turnover_prior;
  vector[2] n0_prior;
  vector[2] rFrac_prior;
  vector[2] sigma_prior;
  vector[2] rS_prior;
  vector[2] dD_prior;

  real<lower=0> K_fixed_val;  //carrying capacity, passed to the ODE as data, so it gets no sensitivities

  //prior only flag
  int<lower=0, upper=1> prior_only;

  //1 for log like and joint prior evalutation
  int<lower=0, upper=1> run_diagnostics;

  //1 solves the ODE at every day in generated quantities. Bloats file sizes roughly 10x
  int<lower=0, upper=1> interpolate_daily;

}

transformed data {
  //days are concatenated like the segments, each patient's days start at 0
  array[n_segments] int daily_from_idx;
  array[n_segments] int daily_to_idx;
  for (p in 1:n_patients) {
    for (i in seg_start[p]:seg_end[p]) {
      daily_from_idx[i] = i == 1 ? 1 : daily_to_idx[i - 1] + 1;
      daily_to_idx[i] = i == seg_start[p] ? daily_from_idx[i] + end_segment_times[i]
                                          : daily_from_idx[i] + end_segment_times[i] - end_segment_times[i - 1] - 1;
    }
  }
  int n_days = daily_to_idx[n_segments]; //all patients' days
  array[n_days] int daily_times;
  for (i in 1:n_segments) {
    for (k in daily_from_idx[i]:daily_to_idx[i]) daily_times[k] = end_segment_times[i] - (daily_to_idx[i] - k);
  }
}

parameters {
  //one value per patient, no pooling
  vector<lower=0, upper=1>[n_patients] cost;
  vector<lower=0, upper=1>[n_patients] rFrac;
  vector<lower=0>[n_patients] rS;
  vector<lower=0, upper=1>[n_patients] n0;
  vector<lower=0, upper=(1 - cost) .* (1 - n0)>[n_patients] turnover;  //turnover > 0 is u < 1 / n0, turnover < (1 - cost)(1 - n0) is u > 1
  vector<lower=0>[n_patients] dD;

  vector<lower=0>[n_patients] sigma;
}

transformed parameters{
  //u = (1 - turnover / (1 - cost)) / n0: the plateau on continuous therapy relative to the starting size. u > 1.2 means progression
  vector[n_patients] u = (1 - turnover ./ (1 - cost)) ./ n0;
  //baseline level on the data scale. When not fitted it equals n0, so the model is compared with the data unscaled


  vector[n_patients] rR = (1 - cost) .* rS;
  vector[n_patients] dS = turnover .* rS;
  vector[n_patients] dR = turnover .* rS;

  //make prior over starting state prior
  array[n_patients] vector<lower=0>[2] y0;
  //setup theta array for ODE
  array[n_patients, 4] real theta;

  //array to keep track of ODE states. This is needed since there are some rows with treatment switches but no PSA readings.
  array[n_out] vector[2] ode_states;
  //some times ODE returns very small but neg values. force these to zero. Claude sugggested reparametrizing to working in log(cells) instead
  vector[n_obs] mu;

  for (p in 1:n_patients) {
    // setup params for the patient
    y0[p][1] = (1 - rFrac[p]) * n0[p];   // S0
    y0[p][2] = rFrac[p] * n0[p]; // R0
    theta[p, 1] = rS[p];
    theta[p, 2] = dS[p];
    theta[p, 3] = dD[p];
    theta[p, 4] = rR[p];

    // go over the patient's segments and calc ODE states for each visit. Even NA PSA measurements.
    for (i in seg_start[p]:seg_end[p]) {
      // get index of measurement times for current segment
      int first_out_time_idx = segment_from_idx[i];
      int last_out_time_idx = segment_to_idx[i];

      // get when time and state from segment starts from idx
      real t_start;
      vector[2] state_at_start;
      if (i == seg_start[p]) {
        t_start = -1e-6;
        state_at_start = log(y0[p]);
      } else {
        t_start = starting_segment_times[i];
        state_at_start = ode_states[first_out_time_idx - 1];
      }

      int treatment = treatment_indicator[i];

      //solve and store ODE states in right indices
      ode_states[first_out_time_idx:last_out_time_idx] = ode_rk45(dpop_dt, state_at_start, t_start, output_times[first_out_time_idx:last_out_time_idx], theta[p], K_fixed_val, treatment);
    }

    // get the ODE solutions at the patient's PSA readings
    for (i in obs_start[p]:obs_end[p]) {
      mu[i] = (exp(ode_states[obs_idx[i]][1]) + exp(ode_states[obs_idx[i]][2])) / n0[p];
    }
  }
}

model {
  cost ~ beta(cost_prior[1], cost_prior[2]);
  turnover ~ beta(turnover_prior[1], turnover_prior[2]);
  target += lognormal_lpdf(u | u_prior[1], u_prior[2]);
  n0 ~ beta(n0_prior[1], n0_prior[2]);
  rFrac ~ beta(rFrac_prior[1], rFrac_prior[2]);
  rS ~ lognormal(rS_prior[1], rS_prior[2]);
  dD ~ lognormal(dD_prior[1], dD_prior[2]);

  sigma ~ lognormal(sigma_prior[1], sigma_prior[2]);

  //likelihood if prior only is not passed.
  if (!prior_only) {
    for (p in 1:n_patients) PSA_norm[obs_start[p]:obs_end[p]] ~ normal(mu[obs_start[p]:obs_end[p]], sigma[p]);
  }

}

generated quantities{
  //posterior predictive PSA: a new measurement at each observation time
  array[n_obs] real PSA_pred;

  //interpolate S and R between obs
  array[interpolate_daily ? n_days : 0] vector[2] daily_pops;
  array[interpolate_daily ? n_days : 0] real mu_daily;
  array[interpolate_daily ? n_days : 0] real PSA_interpolated;

  real lprior; //summed over patients
  vector[n_obs] log_lik;

  for (p in 1:n_patients) {
    PSA_pred[obs_start[p]:obs_end[p]] = normal_rng(mu[obs_start[p]:obs_end[p]], sigma[p]);

    if (interpolate_daily) {
      for (i in seg_start[p]:seg_end[p]) {
        real start_time = i == seg_start[p] ? -1e-6 : starting_segment_times[i]; // set start to tiny val before 0 so that ode solve runs, else actual day
        vector[2] state_at_start = i == seg_start[p] ? log(y0[p]) : ode_states[segment_from_idx[i] - 1]; //output times
        array[daily_to_idx[i] - daily_from_idx[i] + 1] vector[2] log_states = ode_rk45(dpop_dt, state_at_start, start_time, daily_times[daily_from_idx[i]:daily_to_idx[i]],
                                                                                        theta[p], K_fixed_val, treatment_indicator[i]);
        for (k in 1:size(log_states)) {
          int day = daily_from_idx[i] + k - 1;
          daily_pops[day] = exp(log_states[k]) / n0[p];
          mu_daily[day] = sum(daily_pops[day]);
          PSA_interpolated[day] = normal_rng(mu_daily[day], sigma[p]);
        }
      }
    }

    //if flag is on, log liklihood of each observation, used for model comp and sens analysis
    if (run_diagnostics == 1){
      for (i in obs_start[p]:obs_end[p]){
        log_lik[i] = normal_lpdf(PSA_norm[i] | mu[i], sigma[p]);
      }
    }
  }

  //if flag is on, joint prior of the draw, summed over patients
  if (run_diagnostics == 1){
    lprior = lognormal_lpdf(sigma|sigma_prior[1], sigma_prior[2]);
    lprior += beta_lpdf(cost|cost_prior[1], cost_prior[2]);
    lprior += beta_lpdf(turnover | turnover_prior[1], turnover_prior[2]);
    lprior += lognormal_lpdf(u | u_prior[1], u_prior[2]);
    lprior += beta_lpdf(n0|n0_prior[1], n0_prior[2]);
    lprior += beta_lpdf(rFrac|rFrac_prior[1], rFrac_prior[2]);
    lprior += lognormal_lpdf(rS | rS_prior[1], rS_prior[2]);
    lprior += lognormal_lpdf(dD | dD_prior[1], dD_prior[2]);
  }
}

