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
  //partial pooling: per parameter a population mean and spread, and each patient's value on an unbounded scale. offset and
  //multiplier make Stan sample them non-centred, as (value - mean) / spread. The values on the original scale are built in
  //transformed parameters
  real pop_cost_mean;  //logit scale
  real<lower=0> pop_cost_spread;
  vector<offset=pop_cost_mean, multiplier=pop_cost_spread>[n_patients] patient_logit_cost;

  real pop_rFrac_mean;  //logit scale
  real<lower=0> pop_rFrac_spread;
  vector<offset=pop_rFrac_mean, multiplier=pop_rFrac_spread>[n_patients] patient_logit_rFrac;

  real pop_rS_mean;  //log scale
  real<lower=0> pop_rS_spread;
  vector<offset=pop_rS_mean, multiplier=pop_rS_spread>[n_patients] patient_log_rS;

  real pop_n0_mean;  //logit scale
  real<lower=0> pop_n0_spread;
  vector<offset=pop_n0_mean, multiplier=pop_n0_spread>[n_patients] patient_logit_n0;

  real pop_turnover_mean;  //logit of turnover's position in (0, (1 - cost)(1 - n0)), i.e. within u's bounds
  real<lower=0> pop_turnover_spread;
  vector<offset=pop_turnover_mean, multiplier=pop_turnover_spread>[n_patients] patient_logit_turnover_position;

  real pop_dD_mean;  //log scale
  real<lower=0> pop_dD_spread;
  vector<offset=pop_dD_mean, multiplier=pop_dD_spread>[n_patients] patient_log_dD;

  vector<lower=0>[n_patients] sigma;  //each patient get their own, not pooled
}

transformed parameters{

  //patients' values on the original scale
  vector[n_patients] cost = inv_logit(patient_logit_cost);
  vector[n_patients] rFrac = inv_logit(patient_logit_rFrac);
  vector[n_patients] rS = exp(patient_log_rS);
  vector[n_patients] n0 = inv_logit(patient_logit_n0);
  vector[n_patients] turnover = (1 - cost) .* (1 - n0) .* inv_logit(patient_logit_turnover_position);  //0 < turnover < (1 - cost)(1 - n0), i.e. 1 < u < 1 / n0
  vector[n_patients] dD = exp(patient_log_dD);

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
  //population priors matching the no-pool model's priors before its u term (priorDic, turnover truncated to its bounds,
  //2000000 draws, seed 1): centred on their median on the pooling scale, s their sd there. pop mean ~ normal(median, s / sqrt(2)),
  //spread ~ half-normal(0, s / sqrt(2)), so each patient's prior has sd about s. Spreads are half-normal through <lower=0>.
  //Twice the spread scales of model_switchable_u_turnover_normal_hier_partial_pooling_u.stan, whose spreads came out
  //1.7-3x past their scales on the 17 Zhang patients (EXPERIMENTS E52, E55, E56)
  pop_cost_mean ~ normal(logit(0.23), 0.63);
  pop_cost_spread ~ normal(0, 0.63);
  patient_logit_cost ~ normal(pop_cost_mean, pop_cost_spread);

  pop_rFrac_mean ~ normal(logit(0.023), 0.92);
  pop_rFrac_spread ~ normal(0, 0.92);
  patient_logit_rFrac ~ normal(pop_rFrac_mean, pop_rFrac_spread);

  pop_rS_mean ~ normal(log(0.027), 0.28);
  pop_rS_spread ~ normal(0, 0.28);
  patient_log_rS ~ normal(pop_rS_mean, pop_rS_spread);

  pop_n0_mean ~ normal(logit(0.39), 0.47);
  pop_n0_spread ~ normal(0, 0.47);
  patient_logit_n0 ~ normal(pop_n0_mean, pop_n0_spread);

  pop_turnover_mean ~ normal(0.22, 1.03);  //logit of turnover's position in (0, (1 - cost)(1 - n0)), median 0.555
  pop_turnover_spread ~ normal(0, 1.03);
  patient_logit_turnover_position ~ normal(pop_turnover_mean, pop_turnover_spread);

  pop_dD_mean ~ normal(log(1.5), 0.14);
  pop_dD_spread ~ normal(0, 0.14);
  patient_log_dD ~ normal(pop_dD_mean, pop_dD_spread);

  //u prior on top, per patient, as in the no-pool model: ties n0 to the turnover position. Not normalised over the population
  //parameters, so it also pulls the spreads in a little
  target += lognormal_lpdf(u | u_prior[1], u_prior[2]);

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

