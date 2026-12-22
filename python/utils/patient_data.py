import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  
sys.path.append(str(ROOT.parent / 'mathematical_biomarkers' / 'utils')) 
from myUtils import LoadPatientData, GetPatientIDs

COLUMNS = ['Time', 'DrugConcentration', 'Observation', 'psa_raw', 'Cycle', 'PatientId']


def count_cycles(drug):
    """Cycle of each visit, from the treatment at each visit (1 on, 0 off). A new cycle starts each time the treatment goes
    back to what it was at the first visit. Gives Bruchovsky's own cycle labels on every row"""
    drug = list(drug)
    cycles = []
    cycle = 1
    previous = drug[0]
    for entry in drug:
        if entry == drug[0] and previous != drug[0]:  
            cycle += 1
        previous = entry
        cycles.append(cycle)
    return cycles


def load_bruchovsky(data_dir=ROOT / 'dataTanaka' / 'Bruchovsky_et_al'):
    """All Bruchovsky patients. LoadPatientData sorts each record by date, starts Time at 0 and divides PSA by the first PSA.
    A day listed twice keeps the last non-missing value of each column (patients 71 and 95)"""
    parts = []
    for patient_id in GetPatientIDs(data_dir):
        d = LoadPatientData(patient_id, data_dir).groupby('Time', as_index=False).last()
        parts.append(d.rename(columns={'PSA': 'Observation', 'PSA_raw': 'psa_raw', 'CycleId': 'Cycle'})[COLUMNS])
    return pd.concat(parts, ignore_index=True).assign(Dataset='bruchovsky')


def load_zhang(data_dir=ROOT / 'data'):
    """PSA is divided by the first PSA. Cycle goes up each time the treatment is back to what it was at the first visit (count_cycles)"""
    parts = []
    for f in sorted(Path(data_dir).glob('patient*.csv')):
        d = pd.read_csv(f).sort_values('Days')
        parts.append(pd.DataFrame({'Time': d['Days'], 'DrugConcentration': d['Abi'].astype(int), 'Observation': d['PSA'] / d['PSA'].iloc[0],
                                   'psa_raw': d['PSA'], 'Cycle': count_cycles(d['Abi']), 'PatientId': int(f.stem.removeprefix('patient'))}))
    return pd.concat(parts, ignore_index=True).assign(Dataset='zhang')


def load_soc(data_dir=ROOT / 'data_soc'):
    """Standard-of-care controls. PSA is divided by the first PSA (relPSA_Indi in the file is relative to the PSA at treatment start,
    so it is not used). Ids get 2000 added so they don't clash with Bruchovsky (1-109) or Zhang (1001-1020)"""
    d = pd.read_csv(Path(data_dir) / 'controls.csv', encoding='utf-8-sig', usecols=['Days', 'PSA', 'Abi', 'Id']) 
    parts = []
    for patient_id, p in d.groupby('Id'):
        parts.append(pd.DataFrame({'Time': p['Days'], 'DrugConcentration': p['Abi'].astype(int), 'Observation': p['PSA'] / p['PSA'].iloc[0],
                                   'psa_raw': p['PSA'], 'Cycle': count_cycles(p['Abi']), 'PatientId': 2000 + int(patient_id)}))
    return pd.concat(parts, ignore_index=True).assign(Dataset='soc')


def load_all():
    df = pd.concat([load_bruchovsky(), load_zhang(), load_soc()], ignore_index=True)
    return df

if __name__ == '__main__':
    load_all().to_csv(ROOT / 'patients.csv', index=False)

