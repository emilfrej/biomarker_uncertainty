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

  //expected normalised PSA: cells relative to the start, lowered by treatment_psa_reduction while on treatment
  real psa_mean(vector log_state, real n0, real treatment_psa_reduction, int treatment) {
    return sum(exp(log_state)) / n0 * (1 - treatment_psa_reduction * treatment);
  }
}

data {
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
  array[n_obs] int<lower=0, upper=1> obs_treatment; //treatment since the previous visit, at each reading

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
  int n_days = end_segment_times[n_segments] + 1; //days start at 0
  array[n_days] int daily_times;
  for (k in 1:n_days) daily_times[k] = k - 1; //offset daily idx
  array[n_segments] int daily_from_idx;
  array[n_segments] int daily_to_idx;
  for (i in 1:n_segments) {
    daily_to_idx[i] = end_segment_times[i] + 1;
    daily_from_idx[i] = i == 1 ? 1 : daily_to_idx[i - 1] + 1;
  }
}

parameters {
  real<lower=0, upper =1> treatment_psa_reduction;

  real<lower=0, upper=1> cost;
  real<lower=0, upper=1> rFrac;
  real<lower=0> rS;
  real<lower=0, upper=1> n0;
  real<lower=0, upper=(1 - cost) * (1 - n0)> turnover;  //turnover > 0 is u < 1 / n0, turnover < (1 - cost)(1 - n0) is u > 1
  real<lower=0> dD;

  real<lower=0> sigma;
}

transformed parameters{
  //u = (1 - turnover / (1 - cost)) / n0: the plateau on continuous therapy relative to the starting size. u > 1.2 means progression
  real u = (1 - turnover / (1 - cost)) / n0;
  //baseline level on the data scale. When not fitted it equals n0, so the model is compared with the data unscaled


  real rR = (1 - cost) * rS;
  real dS = turnover * rS;
  real dR = turnover * rS;
  
  //make prior over starting state prior
  vector<lower=0>[2]  y0;
  y0[1] = (1 - rFrac) * n0;   // S0
  y0[2] = rFrac * n0; // R0
  
  //setup theta array for ODE
  array[4] real theta;
  theta[1] = rS;
  theta[2] = dS;
  theta[3] = dD;
  theta[4] = rR;
  
  //array to keep track of ODE states. This is needed since there are some rows with treatment switches but no PSA readings. 
  array[n_out] vector[2] ode_states;
  
  // go over the segments and calc ODE states for each visit. Even NA PSA measurements.
  for (i in 1:n_segments) {
    // get index of measurement times for current segment
    int first_out_time_idx = segment_from_idx[i];
    int last_out_time_idx = segment_to_idx[i];
    
    // get when time and state from segment starts from idx
    real t_start;
    vector[2] state_at_start;
    if (i == 1) {
      t_start = -1e-6;                          
      state_at_start = log(y0);
    } else {
      t_start = starting_segment_times[i];
      state_at_start = ode_states[first_out_time_idx - 1];    
    }
    
    int treatment = treatment_indicator[i];
    
    //solve and store ODE states in right indices
    ode_states[first_out_time_idx:last_out_time_idx] = ode_rk45(dpop_dt, state_at_start, t_start, output_times[first_out_time_idx:last_out_time_idx], theta, K_fixed_val, treatment);
  }
  
  // make new vector the size of PSA obs and get the corresponding ODE solutions
  array[n_obs] vector[2] likelihood_states = ode_states[obs_idx];
  
  //some times ODE returns very small but neg values. force these to zero. Claude sugggested reparametrizing to working in log(cells) instead
  vector[n_obs] mu;
  for (i in 1:n_obs){
    mu[i] = psa_mean(likelihood_states[i], n0, treatment_psa_reduction, obs_treatment[i]);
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
  treatment_psa_reduction ~ beta(4, 6);  //fraction of PSA lost on treatment

  sigma ~ lognormal(sigma_prior[1], sigma_prior[2]);
  
  //likelihood if prior only is not passed.
  if (!prior_only) PSA_norm ~ normal(mu, sigma);

}

generated quantities{
  //posterior predictive PSA: a new measurement at each observation time
  array[n_obs] real PSA_pred = normal_rng(mu, sigma);

  //interpolate S and R between obs
  array[interpolate_daily ? n_days : 0] vector[2] daily_pops;  
  array[interpolate_daily ? n_days : 0] real mu_daily;  
  array[interpolate_daily ? n_days : 0] real PSA_interpolated;  
  if (interpolate_daily) {
    array[n_days] vector[2] log_states; 
    for (i in 1:n_segments) {

      real start_time = i == 1 ? -1e-6 : starting_segment_times[i]; // set start to tiny val before 0 so that ode solve runs, else actual day
      vector[2] state_at_start = i == 1 ? log(y0) : ode_states[segment_from_idx[i] - 1]; //output times
      log_states[daily_from_idx[i]:daily_to_idx[i]] = ode_rk45(dpop_dt, state_at_start, start_time, daily_times[daily_from_idx[i]:daily_to_idx[i]],
                                                               theta, K_fixed_val, treatment_indicator[i]);
      for (day in daily_from_idx[i]:daily_to_idx[i]) {
        daily_pops[day] = exp(log_states[day]) / n0;
        mu_daily[day] = psa_mean(log_states[day], n0, treatment_psa_reduction, day == 1 ? 0 : treatment_indicator[i]);  //day 0 is before any dose
        PSA_interpolated[day] = normal_rng(mu_daily[day], sigma);
      }
    }
  }
  real lprior;
  vector[n_obs] log_lik;
  //if flag is on, get log liklihood and prior estimate of making draw
  if (run_diagnostics == 1){
    lprior = lognormal_lpdf(sigma|sigma_prior[1], sigma_prior[2]);
    lprior += beta_lpdf(cost|cost_prior[1], cost_prior[2]);
    lprior += beta_lpdf(turnover | turnover_prior[1], turnover_prior[2]); 
    lprior += lognormal_lpdf(u | u_prior[1], u_prior[2]);
    lprior += beta_lpdf(n0|n0_prior[1], n0_prior[2]);
    lprior += beta_lpdf(rFrac|rFrac_prior[1], rFrac_prior[2]);
    lprior += lognormal_lpdf(rS | rS_prior[1], rS_prior[2]);
    lprior += lognormal_lpdf(dD | dD_prior[1], dD_prior[2]);
    lprior += beta_lpdf(treatment_psa_reduction | 2, 2);
    // for each observation compute the log likelihood of making that observation, used for model comp and sens analysis
    for (i in 1:n_obs){
      log_lik[i] = normal_lpdf(PSA_norm[i] | mu[i], sigma);
    }
  }
}

