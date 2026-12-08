"""forecast_new_patient.ipynb as a script, with two additions: N_WORKERS refits at a time, and WARM: each refit starts from
the all-data fit's draws, step sizes and mass matrix with a short warmup, instead of fit_joint's Pathfinder start and
1000 warmup iterations. Run once with WARM = False and once with WARM = True to compare (separate output folders)"""
import shutil, cmdstanpy, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.special import logsumexp
from fit_routine import ROOT, priorDic, fit_patient
from joint_zhang_fit import MODELS, fit_joint
from utils.stan_data import make_stan_data, make_stan_data_multi, to_stan_prior


#sampling configs
sample_kwargs = {'adapt_delta': 0.8, 'iter_warmup': 1000, 'iter_sampling': 1000, 'interpolate_daily': 0}
WARM = True
WARM_WARMUP = 150 
N_WORKERS = 2
CUT = False  #True: drop readings before first treatment (E61, forecastV4); False: all readings (E60, forecastV3)
OUT = ROOT / 'experiments' / 'hierarchical' / ('forecastV4' if CUT else 'forecastV3')

#setup models
MODEL = 'turnover_normal_partial_pooling_u_wide'  #a key of joint_zhang_fit.MODELS
model = cmdstanpy.CmdStanModel(stan_file=ROOT / 'stan' / MODELS[MODEL][0])

#load in data
all_patients = pd.read_csv(ROOT / 'patients.csv')
patients_df = all_patients[all_patients['Dataset'] == 'zhang']
if CUT:
    patients_df = patients_df[patients_df.groupby('PatientId')['DrugConcentration'].cummax() == 1]  #drop readings before first treatment (BUGS D47)
    first = patients_df.groupby('PatientId')[['Time', 'Observation']].transform('first')  #restart each patient at Time 0, PSA 1
    patients_df = patients_df.assign(Time=patients_df['Time'] - first['Time'], Observation=patients_df['Observation'] / first['Observation'])

patient_ids = patients_df['PatientId'].unique()
priors = {f'{k}_prior': to_stan_prior(d) for k, d in priorDic.items()}
full_data = make_stan_data_multi(patients_df, patient_ids, 0, priors)

#warm start: an all-data fit to the same data, made once (uncut: E56's fit, which V3's refits used)
warm_dir = (OUT if CUT else ROOT / 'experiments' / 'hierarchical') / 'all_data' / f'fits_{MODEL}'
if WARM and not (warm_dir / 'joint.nc').exists():  #fit_joint writes joint.nc last
    fit_joint(patients_df, warm_dir, model, init=MODELS[MODEL][1], **sample_kwargs)
warm_start = cmdstanpy.from_csv(warm_dir / 'joint_csv') if WARM else None



#n ste
N_KNOWNS = [5, 7, 10, 3]

def unseen_readings(j):
    #patient j's readings after the first N_KNOWN, as positions in full_data's readings (Stan positions start at 1)
    return slice(full_data['obs_start'][j] - 1 + N_KNOWN, full_data['obs_end'][j])

def pointwise_elpd(log_lik):
    #log predictive density of each reading: log of the mean density over draws (logsumexp, as arviz; exp would underflow)
    return logsumexp(log_lik, axis=0) - np.log(len(log_lik))

def fit_warm(train, fit_dir):
    shutil.rmtree(fit_dir / 'tmp_csv', ignore_errors=True)  
    inits = [{k: v for k, v in init.items() if k.startswith(('pop_', 'patient_')) or k == 'sigma'}  #parameters only
             for init in warm_start.create_inits(chains=4)]
    model.sample(data=make_stan_data_multi(train, patient_ids, 0, priors), chains=4, inits=inits,
                 step_size=list(warm_start.step_size), inv_metric=list(warm_start.metric), adapt_delta=sample_kwargs['adapt_delta'],
                 iter_warmup=WARM_WARMUP, iter_sampling=sample_kwargs['iter_sampling'], output_dir=fit_dir / 'tmp_csv', show_progress=False)
    (fit_dir / 'tmp_csv').rename(fit_dir / 'joint_csv')  

def fit_one(j, patient_id):
    # remove patients data after step
    train = patients_df.drop(patients_df[patients_df['PatientId'] == patient_id].index[N_KNOWN:]) 
    fit_dir = fits_dir / f'patient_{patient_id}'
    if (fit_dir / ('joint_csv' if WARM else 'joint.nc')).exists():  #fit_joint writes joint.nc last
        return
    print(f'n{N_KNOWN}, patient {patient_id}: fit {j + 1} of {len(patient_ids)} started')
    fit_dir.mkdir(parents=True, exist_ok=True)
    try:
        if WARM:
            fit_warm(train, fit_dir)
        else:
            fit_joint(train, fit_dir, model, init=MODELS[MODEL][1], **sample_kwargs)
    except Exception as e:  #one failed fit skips this patient, not the run
        print(f'n{N_KNOWN}, patient {patient_id}: fit failed, skipped ({e})')
        return
    print(f'patient {patient_id}: done')


if __name__ == '__main__':
    for N_KNOWN in N_KNOWNS:  #at module level, so the functions above use this N_KNOWN and fits_dir
        fits_dir = OUT / f'n{N_KNOWN}' / (f'{MODEL}_warm' if WARM else MODEL)
    
        with ThreadPoolExecutor(N_WORKERS) as pool:
            list(pool.map(fit_one, range(len(patient_ids)), patient_ids))  

        scores = []
        for j, patient_id in enumerate(patient_ids):
            fit_dir = fits_dir / f'patient_{patient_id}'
            try:
                if not (fit_dir / ('joint_csv' if WARM else 'joint.nc')).exists():  #a stopped cold fit leaves a partial joint_csv
                    raise RuntimeError('no finished fit')
                fit = cmdstanpy.from_csv(fit_dir / 'joint_csv')
                log_liks = model.generate_quantities(data=full_data, previous_fit=fit).stan_variable('log_lik')
                lpd = pointwise_elpd(log_liks[:, unseen_readings(j)])
                scores.append({'patient_id': patient_id, 'n_unseen': len(lpd), 'elpd': lpd.sum(), 'elpd_per_reading': lpd.mean(),
                               'divergences': int(fit.divergences.sum())})
            except Exception as e:  #a NaN row, so a failed patient shows in the table
                print(f'n{N_KNOWN}, patient {patient_id}: pooled not scored ({e})')
                scores.append({'patient_id': patient_id, 'elpd': np.nan})

        scores = pd.DataFrame(scores)
        scores.to_csv(fits_dir / 'scores.csv', index=False)
        print(scores)

        #no pooling: each patient fitted alone to its first N_KNOWN readings, scored the same way
        single_model = cmdstanpy.CmdStanModel(stan_file=ROOT / 'stan' / 'model_switchable_u_turnover_normal.stan')
        single_dir = OUT / f'n{N_KNOWN}' / 'turnover_normal_single'
        single_dir.mkdir(parents=True, exist_ok=True)
        single_scores = []
        for patient_id in patient_ids:
            patient_df = patients_df[patients_df['PatientId'] == patient_id]
            csv_dir = single_dir / f'patient_{patient_id}_csv'
            shutil.rmtree(csv_dir, ignore_errors=True)  #refit every run (seconds each); old CSVs would pile up (BUGS D52)
            try:
                fit_patient(patient_df.head(N_KNOWN), patient_id, single_model, priorDic, None, single_dir,
                            save_warmup=False, save_latent_dynamics=False, interpolate_daily=0, show_progress=False,
                            iter_warmup=sample_kwargs['iter_warmup'], iter_sampling=sample_kwargs['iter_sampling'])
                fit = cmdstanpy.from_csv(csv_dir)
                log_liks = single_model.generate_quantities(data=make_stan_data(patients_df, patient_id, 0, priors), previous_fit=fit).stan_variable('log_lik')
                lpd = pointwise_elpd(log_liks[:, N_KNOWN:])
                single_scores.append({'patient_id': patient_id, 'n_unseen': len(lpd), 'elpd': lpd.sum(), 'elpd_per_reading': lpd.mean(),
                                      'divergences': int(fit.divergences.sum())})
            except Exception as e:
                print(f'n{N_KNOWN}, patient {patient_id}: single not scored ({e})')
                single_scores.append({'patient_id': patient_id, 'elpd': np.nan})

        single_scores = pd.DataFrame(single_scores)
        single_scores.to_csv(single_dir / 'scores.csv', index=False)
        print(single_scores)

        rw_model = cmdstanpy.CmdStanModel(stan_file=ROOT / 'stan' / 'random_walk_normal.stan')
        rw_dir = OUT / f'n{N_KNOWN}' / 'random_walk'
        rw_dir.mkdir(parents=True, exist_ok=True)
        rw_scores = []
        for patient_id in patient_ids:
            patient_df = patients_df[patients_df['PatientId'] == patient_id]
            t, y = patient_df['Time'].to_numpy(float), patient_df['Observation'].to_numpy(float)  #Observation is make_stan_data's PSA_norm
            rw_data = {'n_obs': N_KNOWN, 't': t[:N_KNOWN], 'y': y[:N_KNOWN], 'n_future': len(y) - N_KNOWN, 't_future': t[N_KNOWN:], 'y_future': y[N_KNOWN:]}
            try:
                fit = rw_model.sample(data=rw_data, adapt_delta=0.95, show_progress=False)  #a few runs diverged at 0.8 (sigma from 4 steps); costs nothing here
                lpd = pointwise_elpd(fit.stan_variable('log_lik'))
                rw_scores.append({'patient_id': patient_id, 'n_unseen': len(lpd), 'elpd': lpd.sum(), 'elpd_per_reading': lpd.mean(),
                                  'divergences': int(fit.divergences.sum())})
            except Exception as e:
                print(f'n{N_KNOWN}, patient {patient_id}: random walk not scored ({e})')
                rw_scores.append({'patient_id': patient_id, 'elpd': np.nan})

        rw_scores = pd.DataFrame(rw_scores)
        rw_scores.to_csv(rw_dir / 'scores.csv', index=False)
        print(rw_scores)
