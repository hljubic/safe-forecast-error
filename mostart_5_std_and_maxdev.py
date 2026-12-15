import glob
import os
import pandas as pd
from safe import components

# How closely are standard deviation and maximum absolute deviation related with five runs

folder = 'input-sequence-length-ltsf/results'
keys = ['model', 'input_length', 'dataset', 'horizon']

files = sorted(glob.glob(os.path.join(folder, '*', '0[1-5].csv')))
data = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
data['dataset'] = data['model_id'].str.split('_').str[0]
data = data.rename(columns={'seq_len': 'input_length', 'pred_len': 'horizon'})

ratios = []
for metric in ['MSE', 'MAE']:
    local = components(data, keys, metric).reset_index()
    print('---' + metric + '----')
    print('correlation:', round(local['std'].corr(local['maxdev']), 4))

    # without the four configurations with the unstable TimeMixer runs
    unstable = (local['model'] == 'TimeMixer') & (local['input_length'] == 336) & (local['dataset'] == 'ETTm1')
    rest = local[~unstable]
    print('correlation without TimeMixer on ETTm1 at length 336:', round(rest['std'].corr(rest['maxdev']), 3))

    ratios.append(local['maxdev'] / local['std'])

ratios = pd.concat(ratios)
print('---maxdev / std, both metrics----')
print(round(ratios.describe(), 2))
