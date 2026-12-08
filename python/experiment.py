"""run_experiment: generate a synthetic cohort per prior variant and fit it with that prior.

Each variant is a dict of priorDic overrides; {} is the current prior. noise_model: the cohorts' observation noise, 'normal'
or 'lognormal' (generate_u_patients), no default. For each variant a cohort is drawn from that prior
(generate_u_patients, same seed for every variant, so the cohorts share their random draws) and fitted with the same prior.
Everything goes to experiments/<name>/ (gitignored):
    config.json          settings, priors per variant, git commit, Stan file hash; written before any fitting
    <variant>/data/      synth_patients.csv, true_params.csv
    <variant>/fits/      fit_all's output

e.g.
    from scipy import stats
    run_experiment('dD_prior_width', {'s0.1': {},
                                      's0.2': {'dD': stats.lognorm(s=0.2, scale=1.5)},
                                      's0.3': {'dD': stats.lognorm(s=0.3, scale=1.5)}}, noise_model='lognormal')
"""
import hashlib
import json
import subprocess
from datetime import datetime

import cmdstanpy
import numpy as np
from tqdm import tqdm

from fit_routine import ROOT, MODELS, priorDic, fit_all, prior_draws
from utils.synth_data import generate_u_patients

EXPERIMENTS_DIR = ROOT / 'experiments'


def describe(dist):
    """A scipy frozen distribution as text, as in run_info.json"""
    return f'{dist.dist.name}(args={list(dist.args)}, kwds={dist.kwds})'


def git_state():
    """Commit and whether the working tree has uncommitted changes, so a run can be traced to its code"""
    git = lambda *a: subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {'commit': git('rev-parse', 'HEAD'), 'uncommitted_changes': bool(git('status', '--porcelain'))}


def run_experiment(name, variants, noise_model, n_patients=60, seed=1, model='turnover_lognormal', progression='no_effect', adapt_delta=0.95,
                   iter_warmup=500, iter_sampling=500, n_workers=2, quiet=True):
    """Draw and fit one cohort per variant (see the module docstring). variants: {label: overrides}, overrides a dict of
    priorDic entries to replace. Returns the output folder"""
    out = EXPERIMENTS_DIR / name
    if out.exists():
        raise FileExistsError(f'{out} exists; pick another name or delete it')
    for label, overrides in variants.items():
        for k, d in overrides.items():
            if k not in priorDic:
                raise KeyError(f'variant {label}: {k} is not in priorDic')
            #the Stan model reads each prior as one fixed family, so another family would be read with the wrong meaning (BUGS D33)
            if d.dist.name != priorDic[k].dist.name:
                raise ValueError(f'variant {label}: {k} must stay {priorDic[k].dist.name}, the family the Stan model uses, not {d.dist.name}')

    stan_file, init = MODELS[model]
    stan_path = ROOT / 'stan' / stan_file
    out.mkdir(parents=True)
    (out / 'config.json').write_text(json.dumps({
        'name': name, 'started': datetime.now().astimezone().isoformat(timespec='seconds'), 'n_patients': n_patients,
        'seed': seed, 'model': model, 'noise_model': noise_model, 'progression': progression, 'adapt_delta': adapt_delta, 'iter_warmup': iter_warmup,
        'iter_sampling': iter_sampling, 'n_workers': n_workers, 'stan_file': stan_file,
        'stan_sha256': hashlib.sha256(stan_path.read_bytes()).hexdigest(), **git_state(),
        'variants': {label: {k: describe(d) for k, d in {**priorDic, **overrides}.items()} for label, overrides in variants.items()},
    }, indent=2))

    stan_model = cmdstanpy.CmdStanModel(stan_file=stan_path)
    for label, overrides in variants.items():
        prior = {**priorDic, **overrides}
        draws = prior_draws(stan_model, prior, init=init, seed=seed)
        np.random.seed(seed)  #generate_u_patients draws from the global numpy RNG; same seed for every variant
        synth, _ = generate_u_patients(draws, n_patients=n_patients, out_dir=out / label / 'data', check_progression=False,
                                       progression=progression, measure_by_obs=True, noise_model=noise_model)
        with tqdm(total=n_patients, desc=f'{name}/{label}', unit='patient') as bar:
            fit_all(synth, out / label / 'fits', stan_model, prior, False, False, seed=seed, adapt_delta=adapt_delta, init=init,
                    n_workers=n_workers, iter_warmup=iter_warmup, iter_sampling=iter_sampling, quiet=quiet, on_fit_done=bar.update,
                    interpolate_daily=False)
    return out
