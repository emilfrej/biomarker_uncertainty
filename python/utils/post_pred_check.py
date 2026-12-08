"""Posterior predictive check for every fit in a fit_routine output folder: daily S and R (relative to n0) and predicted PSA
per patient, with the treatment periods shaded and the readings on top. Plots are saved in <fit_dir>/posterior_predictive_check"""
from pathlib import Path

import arviz as az
import pandas as pd
from plotnine import (ggplot, aes, geom_rect, geom_ribbon, geom_line, geom_point, scale_fill_manual, scale_color_manual,
                      facet_wrap, labs, theme_minimal, theme)

from utils.stan_data import make_stan_data


def treatment_periods(df, patient_id):
    """On-treatment segments (start, end day) as the model was fitted with them"""
    sd = make_stan_data(df, patient_id, interpolate_daily=False, priors={})
    seg = pd.DataFrame({'start': sd['starting_segment_times'], 'end': sd['end_segment_times'], 'on': sd['treatment_indicator']})
    return seg[seg['on'] == 1]


def post_pred_check(fit_dir, df, diagnose):
    """Plots and saves the cell populations and predicted PSA of the fits patient_<id>.nc in fit_dir (fitted with
    interpolate_daily=True). df is the patient data the fits used. Returns the two plots"""
    fit_dir = Path(fit_dir)
    # Loop through and load in all fits
    idatas = {patient_id: az.from_netcdf(fit_dir / f'patient_{patient_id}.nc') for patient_id in df['PatientId'].unique()}

    diagnostics = None

    if diagnose:
        errors = 0
        diagnostics = {}
        for patient_id, idata in idatas.items():
            has_errors, diagnostics[patient_id] = az.diagnose(idata, return_diagnostics=True)
            errors += has_errors
        print(errors)

    # Median and 95% interval per day, for every patient
    psa_pred, cell_populations, treatment = [], [], []
    for patient_id, idata in idatas.items():
        psa = az.summary(idata, group='posterior_predictive', var_names=['PSA_interpolated'], kind='stats_median', ci_prob=0.95, round_to='none', fmt='xarray')
        pops = az.summary(idata, var_names=['daily_pops'], kind='stats_median', ci_prob=0.95, round_to='none', fmt='xarray')
        psa_pred.append(psa['PSA_interpolated'].to_pandas().T.reset_index().assign(patient_id=patient_id))
        cell_populations.append(pops['daily_pops'].to_dataframe().unstack('summary')['daily_pops'].reset_index().assign(patient_id=patient_id))
        treatment.append(treatment_periods(df, patient_id).assign(patient_id=patient_id))
    psa_pred, cell_populations, treatment = pd.concat(psa_pred), pd.concat(cell_populations), pd.concat(treatment)
    readings = df.rename(columns={'PatientId': 'patient_id', 'Time': 'day'})  #the fitted readings, already normalised

    pops_plot, psa_plot = save_plots(psa_pred, cell_populations, treatment, readings, fit_dir / 'posterior_predictive_check')

    return pops_plot, psa_plot, diagnostics


def save_plots(psa_pred, cell_populations, treatment, readings, out_dir):
    """The two plots of post_pred_check, saved in out_dir. psa_pred and cell_populations have one row per patient and day
    with median, eti95_lb and eti95_ub (cell_populations also population); treatment start, end; all with patient_id"""
    out_dir.mkdir(exist_ok=True)

    pops_plot = (ggplot(cell_populations, aes('day'))
     + geom_rect(treatment, aes(xmin='start', xmax='end'), ymin=-float('inf'), ymax=float('inf'), inherit_aes=False, fill='grey', alpha=0.3)
     + geom_ribbon(aes(ymin='eti95_lb', ymax='eti95_ub', fill='population'), alpha=0.3)
     + geom_line(aes(y='median', color='population'))
     + geom_point(readings, aes('day', 'Observation'), size=1)  #PSA is on the same scale as S + R (mu)
     + scale_fill_manual(values={'S': 'green', 'R': 'red'})
     + scale_color_manual(values={'S': 'green', 'R': 'red'})
     + facet_wrap('patient_id', scales='free')
     + labs(x='day', y='Cell density', title='95% CI Cell densities for Zhang AT patients. Shaded periods indicate treatment.')
     + theme_minimal()
     + theme(figure_size=(16, 12)))
    pops_plot.save(out_dir / 'cell_populations.png', dpi=300, verbose=False)

    psa_plot = (ggplot(psa_pred, aes('day'))
     + geom_rect(treatment, aes(xmin='start', xmax='end'), ymin=-float('inf'), ymax=float('inf'), inherit_aes=False, fill='grey', alpha=0.3)
     + geom_ribbon(aes(ymin='eti95_lb', ymax='eti95_ub'), fill='steelblue', alpha=0.3)
     + geom_line(aes(y='median'), color='navy')
     + geom_point(readings, aes('day', 'Observation'), size=1)
     + facet_wrap('patient_id', scales='free')
     + labs(x='day', y='PSA', title='95% CI Predicted Normalized PSA')
     + theme_minimal()
     + theme(figure_size=(16, 12)))
    psa_plot.save(out_dir / 'psa_pred.png', dpi=300, verbose=False)

    return pops_plot, psa_plot


def daily_summary(da):
    """Median and equal-tailed 95% interval per day, as az.summary(kind='stats_median', ci_prob=0.95), of a joint fit's
    daily output da (dims chain, draw, day and maybe population), with each day's patient_id and day counted from the
    patient's start (the coords day_patient_id and patient_day)"""
    summary = (da.reset_coords(drop=True).quantile([0.025, 0.5, 0.975], dim=['chain', 'draw'])
               .assign_coords(quantile=['eti95_lb', 'median', 'eti95_ub']).to_series().unstack('quantile').reset_index())
    return summary.assign(patient_id=da['day_patient_id'].values[summary['day']], day=da['patient_day'].values[summary['day']])


def post_pred_check_joint(fit_dir, df, diagnose):
    """post_pred_check for a joint fit (noise_experiment_no_pool.py): <fit_dir>/joint.nc holds all patients, with the daily
    outputs joined along day and labelled by the coords day_patient_id and patient_day. Same plots, saved in
    <fit_dir>/posterior_predictive_check. Returns the two plots and az.diagnose's output for the whole fit"""
    fit_dir = Path(fit_dir)
    idata = az.from_netcdf(fit_dir / 'joint.nc')

    diagnostics = None
    if diagnose:
        has_errors, diagnostics = az.diagnose(idata, return_diagnostics=True)  #once: the patients share one run
        print(int(has_errors))

    psa_pred = daily_summary(idata.posterior_predictive['PSA_interpolated'])
    cell_populations = daily_summary(idata.posterior['daily_pops'])
    treatment = pd.concat([treatment_periods(df, patient_id).assign(patient_id=patient_id) for patient_id in df['PatientId'].unique()])
    readings = df.rename(columns={'PatientId': 'patient_id', 'Time': 'day'})  #the fitted readings, already normalised

    pops_plot, psa_plot = save_plots(psa_pred, cell_populations, treatment, readings, fit_dir / 'posterior_predictive_check')
    return pops_plot, psa_plot, diagnostics
