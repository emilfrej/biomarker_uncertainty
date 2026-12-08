"""noise_experiment.py for the no-pooling model: each dataset's patients in one fit of
model_switchable_u_turnover_normal_hier.stan, saved as one joint.nc with the rows labelled by patient, checked with
post_pred_check_joint"""
import contextlib
import json
import shutil
import time
from datetime import datetime

import arviz as az
import cmdstanpy
import numpy as np
import pandas as pd
from scipy.special import logit

from fit_routine import ROOT, SAMPLER_SEED, priorDic
from utils.post_pred_check import post_pred_check_joint
from utils.stan_data import to_stan_prior, make_stan_data_multi, turnover_init

#joint models: name -> (Stan file, init(n_patients, rng) giving one start for all patients). Fits go to fits_<name>
FIT = ['turnover_normal_partial_pooling_u_wide']
REFIT = False
ADAPT_DELTA = 0.8
ITER_WARMUP = 1000
ITER_SAMPLING = 1000
INTERPOLATE_DAILY = False
QUIET = False  #silence cmdstan fit
SEED = 1  #inits
OUT = ROOT / 'experiments' / 'hierarchical' / 'logo'

#parameters with one entry per patient
PER_PATIENT = ['cost', 'rFrac', 'rS', 'n0', 'turnover', 'dD', 'sigma', 'u', 'rR', 'dS', 'dR']


def no_pool_init(n_patients, rng):
    """turnover_init for each patient, as one init with a vector entry per patient"""
    inits = [turnover_init(priorDic, rng) for _ in range(n_patients)]
    return {k: [init[k] for init in inits] for k in inits[0]}


#partial pooling model: each pooled parameter's patient values and the centre of its population mean's prior
#shortcut: centres copied from the model block of model_switchable_u_turnover_normal_hier_partial_pooling.stan, change both together
PARTIAL_POOLING_CENTRES = {'cost': ('patient_logit_cost', logit(0.23)), 'rFrac': ('patient_logit_rFrac', logit(0.023)),
                           'rS': ('patient_log_rS', np.log(0.027)), 'n0': ('patient_logit_n0', logit(0.39)),
                           'turnover': ('patient_logit_turnover_position', 0.22), 'dD': ('patient_log_dD', np.log(1.5))}


def partial_pooling_init(n_patients, rng):
    """Start for the partial pooling model: each population mean near its prior's centre, a small spread, the patients
    around the mean; sigma from priorDic for each patient"""
    init = {'sigma': priorDic['sigma'].rvs(n_patients, random_state=rng).tolist()}
    for k, (patient_name, centre) in PARTIAL_POOLING_CENTRES.items():
        mean, spread = centre + rng.normal(0, 0.1), rng.uniform(0.1, 0.3)
        init |= {f'pop_{k}_mean': mean, f'pop_{k}_spread': spread, patient_name: (mean + spread * rng.normal(size=n_patients)).tolist()}
    return init


MODELS = {'turnover_normal_no_pool': ('model_switchable_u_turnover_normal_hier_no_pool.stan', no_pool_init),
          'turnover_normal_partial_pooling': ('model_switchable_u_turnover_normal_hier_partial_pooling.stan', partial_pooling_init),
          'turnover_normal_partial_pooling_u': ('model_switchable_u_turnover_normal_hier_partial_pooling_u.stan', partial_pooling_init),
          'turnover_normal_partial_pooling_u_wide': ('model_switchable_u_turnover_normal_hier_partial_pooling_u_wide.stan', partial_pooling_init)}


def label_rows(idata, stan_data, patient_ids):
    """Coords naming the patient of every entry: patient (the patient dim), and on the joined dims obs, out and day
    obs_patient_id / obs_time, out_patient_id, day_patient_id / patient_day (the day counted from the patient's start)"""
    n_obs = np.array(stan_data['obs_end']) - np.array(stan_data['obs_start']) + 1
    out_from = np.array(stan_data['segment_from_idx'])[np.array(stan_data['seg_start']) - 1]
    n_out = np.array(stan_data['segment_to_idx'])[np.array(stan_data['seg_end']) - 1] - out_from + 1
    n_days = np.array(stan_data['end_segment_times'])[np.array(stan_data['seg_end']) - 1] + 1  #each patient's days start at 0
    coords = {'patient': ('patient', patient_ids),
              'obs_patient_id': ('obs', np.repeat(patient_ids, n_obs)),
              'obs_time': ('obs', np.array(stan_data['output_times'])[np.array(stan_data['obs_idx']) - 1]),
              'out_patient_id': ('out', np.repeat(patient_ids, n_out)),
              'day_patient_id': ('day', np.repeat(patient_ids, n_days)),
              'patient_day': ('day', np.concatenate([np.arange(n) for n in n_days]))}
    for group in idata.children:
        ds = idata[group].to_dataset()
        idata[group] = ds.assign_coords({k: v for k, v in coords.items() if v[0] in ds.dims})
    return idata


def fit_joint(df, fit_dir, stan_model, adapt_delta, iter_warmup, iter_sampling, interpolate_daily, init=no_pool_init, seed=1):
    """Fit all patients in df in one run and save it as <fit_dir>/joint.nc (groups as fit_patient's, the rows labelled
    by label_rows). The prior group is the model's own prior (prior_only = 1) for one patient, the same for every patient"""
    fit_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(fit_dir / 'joint_csv', ignore_errors=True)  #a rerun's CmdStan CSVs would pile up next to the old ones (BUGS D52)
    shutil.copy(stan_model.stan_file, fit_dir)
    patient_ids = df['PatientId'].unique().tolist()
    priors = {f'{k}_prior': to_stan_prior(d) for k, d in priorDic.items()}
    stan_data = make_stan_data_multi(df, patient_ids, interpolate_daily, priors)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    #prior: the model's own, for the first patient's data layout (prior_only ignores the readings), as sample_prior
    prior_fit = stan_model.sample(data=make_stan_data_multi(df, patient_ids[:1], 0, priors) | {'prior_only': 1}, chains=4,
                                  seed=SAMPLER_SEED, refresh=100, inits=[init(1, rng) for _ in range(4)], adapt_delta=adapt_delta,
                                  iter_warmup=iter_warmup, iter_sampling=iter_sampling, show_progress=False)
    prior = az.from_cmdstanpy(posterior=prior_fit, dims={k: ['patient'] for k in PER_PATIENT}).posterior.to_dataset()
    prior = prior[PER_PATIENT].isel(patient=0).drop_vars('patient')

    #only the start values are needed, so no daily solves
    pathfinder_fit = stan_model.pathfinder(data=stan_data | {'interpolate_daily': 0}, seed=SAMPLER_SEED, refresh=100, inits=init(len(patient_ids), rng))
    post_fit = stan_model.sample(data=stan_data, chains=4, seed=SAMPLER_SEED, refresh=100, inits=pathfinder_fit.create_inits(seed=SAMPLER_SEED, chains=4),
                                 adapt_delta=adapt_delta, show_progress=True, output_dir=fit_dir / 'joint_csv',
                                 iter_warmup=iter_warmup, iter_sampling=iter_sampling)
    seconds = time.time() - t0
    dims = {k: ['patient'] for k in PER_PATIENT} | {
        'y0': ['patient', 'population'], 'theta': ['patient', 'theta_dim'], 'ode_states': ['out', 'population'],
        'mu': ['obs'], 'PSA_pred': ['obs'], 'log_lik': ['obs'], 'PSA': ['obs'],
        'daily_pops': ['day', 'population'], 'mu_daily': ['day'], 'PSA_interpolated': ['day']}
    idata = az.from_cmdstanpy(posterior=post_fit, posterior_predictive=['PSA_pred', 'PSA_interpolated'] if interpolate_daily else 'PSA_pred',
                              observed_data={'PSA': np.array(stan_data['PSA_norm'])}, dims=dims, coords={'population': ['S', 'R']})
    #as fit_patient: PSA_pred named as the readings, log_lik not saved, sample_stats on the posterior draws
    idata['posterior_predictive'] = idata.posterior_predictive.to_dataset().rename({'PSA_pred': 'PSA'})
    idata['posterior'] = idata.posterior.to_dataset().drop_vars('log_lik', errors='ignore')
    idata['sample_stats'] = idata.sample_stats.to_dataset().isel(draw=slice(-idata.posterior.sizes['draw'], None)).assign_coords(draw=idata.posterior.draw)
    idata['prior'] = prior
    label_rows(idata, stan_data, patient_ids).to_netcdf(fit_dir / 'joint.nc')

    run_info = {'finished': datetime.now().astimezone().isoformat(timespec='seconds'), 'stan_file': str(stan_model.stan_file),
                'patients': [int(p) for p in patient_ids], 'adapt_delta': adapt_delta, 'init_seed': seed, 'sampler_seed': SAMPLER_SEED,
                'iter_warmup': iter_warmup, 'iter_sampling': iter_sampling, 'interpolate_daily': interpolate_daily,
                'priors': {k: {'scipy': f'{d.dist.name}(args={list(d.args)}, kwds={d.kwds})', 'stan': [float(x) for x in to_stan_prior(d)]}
                           for k, d in priorDic.items()},
                'divergences': int(post_fit.divergences.sum()), 'prior_divergences': int(prior_fit.divergences.sum()),
                'total_seconds': round(seconds, 2)}
    (fit_dir / 'run_info.json').write_text(json.dumps(run_info, indent=2))
    return run_info


if __name__ == '__main__':
    print(f'fitint: models={FIT}, REFIT={REFIT}, ADAPT_DELTA={ADAPT_DELTA}, output in {OUT}')
    patient_data = pd.read_csv(ROOT / 'patients.csv')
    zhang = patient_data[patient_data['Dataset']=='zhang']
    #all patients, then each patient left out in turn, saved for leave-one-patient-out predictions later
    dfs = {'all_data': zhang} | {f'without_{patient_id}': zhang[zhang['PatientId'] != patient_id] for patient_id in zhang['PatientId'].unique()}
    for name, df in dfs.items():
        print(f'Fitting data: ', name)
        for model in FIT:
            stan_file, init = MODELS[model]
            fit_dir = OUT / name / f'fits_{model}'
            if REFIT or not (fit_dir / 'joint.nc').exists():
                with cmdstanpy.disable_logging() if QUIET else contextlib.nullcontext():
                    run_info = fit_joint(df, fit_dir, cmdstanpy.CmdStanModel(stan_file=ROOT / 'stan' / stan_file), init=init, seed=SEED,
                                         adapt_delta=ADAPT_DELTA, iter_warmup=ITER_WARMUP, iter_sampling=ITER_SAMPLING,
                                         interpolate_daily=INTERPOLATE_DAILY)
                print(f"{name} {model}: {run_info['total_seconds']} s, {run_info['divergences']} divergences")
            if INTERPOLATE_DAILY:  #the plots need daily_pops and PSA_interpolated
                post_pred_check_joint(fit_dir, df, diagnose=True)
