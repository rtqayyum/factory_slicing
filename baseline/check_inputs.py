"""Rebuild the compact frozen scheduling inputs from the six deposited source tables."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def check():
    summary = {}
    metadata = json.loads((ROOT/'sources'/'archive_digests.json').read_text())
    study = ROOT/'sources'/'derived'
    for cohort, digests in metadata.items():
        data = study/cohort
        for name, expected in digests.items():
            actual = hashlib.sha256((data/name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f'Source table checksum mismatch: {data/name}')
        raw = pd.read_csv(data/'predictions.csv.gz',usecols=['idx','camera','stage','split','bad','boost','product'])
        test = raw.loc[(raw.split == 'random') & (raw.stage == 'test')]
        scores = test.pivot(index='idx',columns='camera',values='boost').sort_index()
        assert scores.shape[1] == 5 and scores.notna().all().all()
        parts = test.drop_duplicates('idx').set_index('idx').loc[scores.index]
        schedule = pd.read_csv(data/'schedules.csv').query("split=='random'").set_index('product')
        profiles = pd.read_csv(data/'runtime.csv.gz')
        names, indices = np.unique(parts['product'].to_numpy(),return_inverse=True)
        times = {p: np.array([rows.loc[rows.camera.eq(v),'ms'].to_numpy()[:16]
                               for v in range(5)]) for p,rows in profiles.groupby('product')}
        active = schedule.loc[parts['product']]
        compact = ROOT/'directcmp'/'replay'/'inputs'/f'{cohort}.npz'
        with np.load(compact) as packed:
            for key, values in {
                    'scores':np.rint(scores.to_numpy()*255).astype('int32'),
                    'bad':parts.bad.to_numpy('uint8'), 'names':names.astype(str), 'indices':indices,
                    'profiles':np.asarray([times[n] for n in names]),
                    'masks':active.timer_mask.to_numpy('int32'),
                    'timers':active.timer_fraction.to_numpy('float64'),
                    'historical_cut':int(schedule.cut.unique().item())}.items():
                np.testing.assert_array_equal(packed[key],values,err_msg=f'{cohort}: {key}')
            summary[cohort] = {'unique_parts':len(scores),'products':len(names),
                               'intact':int((~packed['bad'].astype(bool)).sum()),'cutoff':int(packed['historical_cut'])}
    return summary


if __name__ == '__main__':
    print(json.dumps(check(),indent=2))
