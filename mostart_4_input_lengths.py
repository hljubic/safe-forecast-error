import glob
import os
import pandas as pd
from safe import components, overall

# Table 7: input lengths compared by the average score of the six models

folder = 'input-sequence-length-ltsf/results'
keys = ['model', 'input_length', 'dataset', 'horizon']

files = sorted(glob.glob(os.path.join(folder, '*', '0[1-5].csv')))
data = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
data['dataset'] = data['model_id'].str.split('_').str[0]
data = data.rename(columns={'seq_len': 'input_length', 'pred_len': 'horizon'})

for metric in ['MSE', 'MAE']:
    local = components(data, keys, metric)
    models = overall(local, ['input_length', 'model'])
    lengths = models.groupby('input_length').mean()

    scores = lengths[['std', 'maxdev']].copy()
    for w in [0, 0.5, 1]:
        name = 'SAFE(' + str(w) + ',' + str(w) + ')'
        scores[name] = lengths['mean'] + w * lengths['std'] + w * lengths['maxdev']
    ranks = scores.drop(columns=['std', 'maxdev']).rank().astype(int)

    print('---' + metric + ' scores----')
    print(round(scores, 4))
    print('---' + metric + ' ranks----')
    print(ranks)
    print('---' + metric + ' at (1,1), five decimals----')
    print(round(scores['SAFE(1,1)'], 5))

    scores.to_csv('analysis/mostart_input_lengths_' + metric + '.csv')

# MSE without TimeMixer
local = components(data, keys, 'MSE')
models = overall(local, ['input_length', 'model'])
lengths = models.drop('TimeMixer', level='model').groupby('input_length').mean()

scores = pd.DataFrame()
for w in [0, 0.5, 1]:
    name = 'SAFE(' + str(w) + ',' + str(w) + ')'
    scores[name] = lengths['mean'] + w * lengths['std'] + w * lengths['maxdev']

print('---MSE without TimeMixer----')
print(round(scores, 4))
print(scores.idxmin())

# the five TimeMixer runs behind the large deviation at input length 336
runs = data[(data['model'] == 'TimeMixer') & (data['input_length'] == 336) &
            (data['dataset'] == 'ETTm1') & (data['horizon'] == 96)]
print('---TimeMixer, ETTm1, input length 336, horizon 96----')
print(round(runs['MSE'].sort_values(), 2).tolist())
