import cmdstanpy
import pandas as pd
from tqdm import tqdm

from fit_routine import ROOT, MODELS, priorDic, fit_all
from utils.post_pred_check import post_pred_check

FIT = ['turnover_normal', 'turnover_normal_drop_psa']  
REFIT = False
ADAPT_DELTA = 0.8
N_WORKERS = 2  #patients fitted at once
ITER_WARMUP = 1000
ITER_SAMPLING = 1000
INTERPOLATE_DAILY = True
QUIET = True  #silence cmdstan fit
OUT = ROOT / 'experiments' / 'full_cycle_more_sig'

if __name__ == '__main__':
    print(f'noise_experiment: models={FIT}, REFIT={REFIT}, ADAPT_DELTA={ADAPT_DELTA}, output in {OUT}')
    patient_data = pd.read_csv(ROOT / 'patients.csv')
    dfs = {'all_data': patient_data[patient_data['Dataset']=='zhang'], 'soc': patient_data[patient_data['Dataset'] == 'soc']}
    #dfs = {'all_data': patient_data, 'first_cycle': patient_data[patient_data['Cycle'] == 1], 'soc': patient_data[patient_data['Dataset'] == 'soc']}
    for name, df in dfs.items():
        print(f'Fitting data: ', name)
        for model in FIT:
            stan_file, init = MODELS[model]
            fit_dir = OUT / name / f'fits_{model}'
            with tqdm(total=df['PatientId'].nunique(), desc=model, unit='patient') as bar:
                fit_all(df, fit_dir, cmdstanpy.CmdStanModel(stan_file=ROOT / 'stan' / stan_file), priorDic,
                        seed=1, overwrite=REFIT, init=init, adapt_delta=ADAPT_DELTA, n_workers=N_WORKERS, iter_warmup=ITER_WARMUP,
                        iter_sampling=ITER_SAMPLING, save_warmup=False, save_latent_dynamics=False, interpolate_daily=INTERPOLATE_DAILY, quiet=QUIET,
                        on_fit_done=bar.update)
            if INTERPOLATE_DAILY:  #the plots need daily_pops and PSA_interpolated
                post_pred_check(fit_dir, df, diagnose=True)
