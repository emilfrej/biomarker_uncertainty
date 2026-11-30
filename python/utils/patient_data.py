import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  
sys.path.append(str(ROOT.parent / 'mathematical_biomarkers' / 'utils')) 
from myUtils import LoadPatientData, GetPatientIDs

COLUMNS = ['Time', 'DrugConcentration', 'Observation', 'Cycle', 'PatientId']


def load_bruchovsky(data_dir=ROOT / 'dataTanaka' / 'Bruchovsky_et_al'):
    """All Bruchovsky patients. LoadPatientData sorts each record by date, starts Time at 0 and divides PSA by the first PSA.
    A day listed twice keeps the last non-missing value of each column (patients 71 and 95)"""
    parts = []
    for patient_id in GetPatientIDs(data_dir):
        d = LoadPatientData(patient_id, data_dir).groupby('Time', as_index=False).last()
        parts.append(d.rename(columns={'PSA': 'Observation', 'CycleId': 'Cycle'})[COLUMNS])
    return pd.concat(parts, ignore_index=True).assign(Dataset='bruchovsky')


def load_zhang(data_dir=ROOT / 'data'):
    """PSA is divided by the first PSA. Cycle counts treatment segments"""
    parts = []
    for f in sorted(Path(data_dir).glob('patient*.csv')):
        d = pd.read_csv(f).sort_values('Days')
        parts.append(pd.DataFrame({'Time': d['Days'], 'DrugConcentration': d['Abi'].astype(int), 'Observation': d['PSA'] / d['PSA'].iloc[0],
                                   'Cycle': (d['Abi'] != d['Abi'].shift()).cumsum(), 'PatientId': int(f.stem.removeprefix('patient'))}))
    return pd.concat(parts, ignore_index=True).assign(Dataset='zhang')


def load_all():
    df = pd.concat([load_bruchovsky(), load_zhang()], ignore_index=True)
    return df

if __name__ == '__main__':
    load_all().to_csv(ROOT / 'patients.csv', index=False)

