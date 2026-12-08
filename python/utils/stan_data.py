"""Helpers for fitting model_switchable_u_turnover_lognormal.stan and _normal.stan"""
import numpy as np
import pandas as pd


def to_stan_prior(dist):
    """scipy beta(a, b) -> [a, b], scipy lognorm(s, scale) -> [log(scale), s] as in Stan's lognormal(mu, sigma),
    scipy norm(loc, scale) -> [loc, scale] as in Stan's normal(mu, sigma)"""
    if dist.dist.name == 'beta':
        return list(dist.args)
    if dist.dist.name == 'lognorm':
        return [float(np.log(dist.kwds['scale'])), dist.kwds['s']]
    if dist.dist.name == 'norm':
        return [dist.kwds['loc'], dist.kwds['scale']]
    raise ValueError(f"No Stan conversion for {dist.dist.name}")


def prior_init(priorDic, rng):
    """Inits for one chain, drawn from the scipy priors"""
    return {k: d.rvs(random_state=rng) for k, d in priorDic.items()}


def turnover_init(priorDic, rng):
    """prior_init without u for model_switchable_u_turnover_lognormal.stan and _normal.stan, redrawn until turnover is within
    its bounds: 0 < turnover < (1 - cost)(1 - n0), i.e. 1 < u < 1 / n0"""
    while True:
        init = prior_init({k: d for k, d in priorDic.items() if k != 'u'}, rng)
        if init['turnover'] < (1 - init['cost']) * (1 - init['n0']):
            return init


def make_stan_data(patients_df, patient_id, interpolate_daily, priors):
    """Stan data for model_switchable_u_turnover_lognormal.stan and _normal.stan,
    from one patient's rows (columns PatientId, Time, DrugConcentration, Observation).
    K is fixed at 1"""
    visits = patients_df[patients_df['PatientId'] == patient_id]
    obs = visits[visits['Observation'].notna()] 
    visits['dose_shifted'] = visits['DrugConcentration'].shift()
    visits = visits[visits['Observation'].notna() | (visits['DrugConcentration'] != visits['dose_shifted'])] #keep rows with obs, and rows in real data with only a treatment change but no obs
    visits = visits[visits['Time'] <= obs['Time'].max()] #drop rows after last obs if no obs
    visits['segment'] = (visits['DrugConcentration']!= visits['dose_shifted']).cumsum()

    segments = visits.groupby('segment', as_index=False).agg(segment_start_time=('Time', 'first'),
                                                        Treatment=('DrugConcentration', 'first'))
    segments['segment_end_time'] = segments['segment_start_time'].shift(-1, fill_value=visits['Time'].max()) # give last end time final time in data
    segments = segments[segments['segment_end_time'] > segments['segment_start_time']] #treatment change at last visit has no follow up, so drop it
    output_times = pd.concat([visits['Time'], segments['segment_end_time']]).drop_duplicates().sort_values().tolist() #account for rows in real data that only treatment change but no ons
    segments['segment_to_idx'] = [output_times.index(t) + 1 for t in segments['segment_end_time']] # get idx of row n data where segment ends. account for python being 0 indexed
    segments['segment_from_idx'] = segments['segment_to_idx'].shift(1, fill_value=0) + 1 #same as abv

    return {
        #segments for ODE
        'n_out':                  len(output_times),
        'output_times':           output_times,
        'n_segments':             len(segments),
        'segment_from_idx':       segments['segment_from_idx'].tolist(),
        'segment_to_idx':         segments['segment_to_idx'].tolist(),
        'starting_segment_times': segments['segment_start_time'].astype(int).tolist(),
        'end_segment_times':      segments['segment_end_time'].astype(int).tolist(),
        'treatment_indicator':    segments['Treatment'].astype(int).tolist(),
        #observations
        'n_obs':                  len(obs),
        'obs_idx':                [output_times.index(t) + 1 for t in obs['Time']],
        'PSA_norm':               obs['Observation'].tolist(),
        'obs_treatment':          visits.loc[obs.index, 'dose_shifted'].fillna(0).astype(int).tolist(), #treatment since the previous visit
        'K_fixed_val':            1,
        **priors,
        #1 samples the prior only
        'prior_only':             0,
        'run_diagnostics':        1,
        #1 solves the ODE at every day in generated quantities. Bloats file sizes by 10x
        'interpolate_daily':      interpolate_daily,
    }



def make_stan_data_multi(patients_df, patient_ids, interpolate_daily, priors):
    """Stan data for model_switchable_u_turnover_normal_hier.stan (no pooling): make_stan_data for each patient,
    concatenated patient after patient. Patient p (1.. in the order of patient_ids) has segments seg_start[p]..seg_end[p]
    and readings obs_start[p]..obs_end[p]"""
    per_patient = [make_stan_data(patients_df, patient_id, interpolate_daily, priors) for patient_id in patient_ids]
    stan_data = per_patient[0] | {k: [] for k in ['output_times', 'segment_from_idx', 'segment_to_idx', 'starting_segment_times',
                                                  'end_segment_times', 'treatment_indicator', 'obs_idx', 'PSA_norm',
                                                  'obs_treatment', 'seg_start', 'seg_end', 'obs_start', 'obs_end']}
    for sd in per_patient:
        offset = len(stan_data['output_times'])  #idx into output_times shift by the earlier patients' outputs
        stan_data['seg_start'].append(len(stan_data['treatment_indicator']) + 1)
        stan_data['obs_start'].append(len(stan_data['PSA_norm']) + 1)
        for k in ['segment_from_idx', 'segment_to_idx', 'obs_idx']:
            stan_data[k] += [i + offset for i in sd[k]]
        for k in ['output_times', 'starting_segment_times', 'end_segment_times', 'treatment_indicator', 'PSA_norm', 'obs_treatment']:
            stan_data[k] += sd[k]
        stan_data['seg_end'].append(len(stan_data['treatment_indicator']))
        stan_data['obs_end'].append(len(stan_data['PSA_norm']))
    return stan_data | {'n_patients': len(patient_ids), 'n_out': len(stan_data['output_times']),
                        'n_segments': len(stan_data['treatment_indicator']), 'n_obs': len(stan_data['PSA_norm'])}
