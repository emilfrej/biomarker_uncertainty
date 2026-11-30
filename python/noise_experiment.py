import cmdstanpy
import pandas as pd
from tqdm import tqdm

from fit_routine import ROOT, MODELS, priorDic, fit_all

FIT = ['turnover_lognormal', 'turnover_normal']  
DATA = 'zhang_u'  #data folder
REFIT = True
ADAPT_DELTA = 0.95
N_WORKERS = 2  #patients fitted at once
ITER_WARMUP = 1000
ITER_SAMPLING = 1000
QUIET = True  #silence cmdstan fit
OUT = ROOT / 'experiments' / 'noise_model'

if __name__ == '__main__':
    print(f'noise_experiment: models={FIT}, data={DATA}, REFIT={REFIT}, ADAPT_DELTA={ADAPT_DELTA}, output in {OUT}')
    df = pd.read_csv(ROOT / DATA / 'synth_patients.csv')
    for model in FIT:
        stan_file, init = MODELS[model]
        with tqdm(total=df['PatientId'].nunique(), desc=model, unit='patient') as bar:
            fit_all(df, OUT / DATA / f'fits_{model}', cmdstanpy.CmdStanModel(stan_file=ROOT / 'stan' / stan_file), priorDic,
                    seed=1, overwrite=REFIT, init=init, adapt_delta=ADAPT_DELTA, n_workers=N_WORKERS, iter_warmup=ITER_WARMUP,
                    iter_sampling=ITER_SAMPLING, save_warmup=False, save_latent_dynamics=False, quiet=QUIET, on_fit_done=bar.update)
