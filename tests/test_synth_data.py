#tests for python/utils/synth_data.py. Run from biomarker_uncertainty/: ../at-modelling/.venv/bin/python -m pytest
import numpy as np
import pytest
from scipy import stats

from utils.synth_data import generate_u_patients


@pytest.mark.slow
def test_resistant_non_progressors_match_u_below_threshold(tmp_path):
    """Under progression='no_effect' a fully resistant tumour levels off at u x start, so it cannot progress when u <= 1.2.
    The number of 1000 patients that end mostly resistant (R / (S + R) > 0.9) without progressing should match the expected
    number of u <= 1.2 draws in the turnover model's prior (fit_routine.prior_draws), which are all within its bounds. A few minutes"""
    import cmdstanpy
    from fit_routine import ROOT, MODELS, priorDic, prior_draws
    stan_file, init = MODELS['turnover_lognormal']
    draws = prior_draws(cmdstanpy.CmdStanModel(stan_file=ROOT / 'stan' / stan_file), priorDic, init=init, seed=1)
    p_low_u = (draws.u <= 1.2).mean()

    np.random.seed(1)
    synth_df, _ = generate_u_patients(draws, n_patients=1000, out_dir=tmp_path / 'synth', check_progression=False, progression='no_effect', measure_by_obs=False, noise_model='lognormal')
    last = synth_df.sort_values('Time').groupby('PatientId').tail(1)
    n_resistant = int((~last['Progressed'].astype(bool) & (last['R'] / (last['S'] + last['R']) > 0.9)).sum())
    assert stats.binomtest(n_resistant, 1000, p_low_u).pvalue > 0.01, f'{n_resistant} resistant non-progressors, expected {1000 * p_low_u:.1f}'
