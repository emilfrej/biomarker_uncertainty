#tests for python/utils/patient_data.py. Run from biomarker_uncertainty/: ../at-modelling/.venv/bin/python -m pytest
import pytest

from utils.patient_data import ROOT, count_cycles, load_bruchovsky


def test_count_cycles():
    assert count_cycles([0, 0, 1, 1, 0, 0, 1, 0, 1]) == [1, 1, 1, 1, 2, 2, 2, 3, 3]  #starts off: new cycle at each return to off
    assert count_cycles([1, 1, 0, 1]) == [1, 1, 1, 2]  #starts on: new cycle at each restart
    assert count_cycles([1, 1, 1]) == [1, 1, 1]


@pytest.mark.skipif(not (ROOT / 'dataTanaka' / 'Bruchovsky_et_al').exists(), reason='Bruchovsky data not here (gitignored)')
def test_count_cycles_gives_bruchovsky_labels():
    df = load_bruchovsky()
    assert (df.groupby('PatientId')['DrugConcentration'].transform(count_cycles) == df['Cycle']).all()
