import glob
import os
import pandas as pd
from safe import components, overall, first_change

# Table 4: comparisons in which the first model changes when alpha = beta = w

folder = 'input-sequence-length-ltsf/results'
keys = ['model', 'input_length', 'dataset', 'horizon']

# five files for every model and input length (01.csv - 05.csv), one per training run
files = sorted(glob.glob(os.path.join(folder, '*', '0[1-5].csv')))
data = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
data['dataset'] = data['model_id'].str.split('_').str[0]
data = data.rename(columns={'seq_len': 'input_length', 'pred_len': 'horizon'})
print('runs:', len(data))

result = []
for metric in ['MSE', 'MAE']:
    local = components(data, keys, metric)
    models = overall(local, ['input_length', 'model'])

    for length in [48, 72, 96, 168, 336]:
        table = models.loc[length]
        first, second, w = first_change(table)

        if w > 1:
            print(metric, length, first, 'is first for every w from 0 to 1')
            continue

        print('---' + metric + ', input length ' + str(length) + '----')
        print(first, 'is first by mean error,', second, 'is first above w =', round(w, 3))
        print(round(table.loc[[first, second]], 4))

        print('difference in %')
        print(round(100 * (table.loc[second] / table.loc[first] - 1), 2))

        safe_11 = table['mean'] + table['std'] + table['maxdev']
        print('rank of', first, 'at (1,1):', int(safe_11.rank()[first]))
        print('first at (1,0):', (table['mean'] + table['std']).idxmin())
        print('first at (0,1):', (table['mean'] + table['maxdev']).idxmin())
        print('first at (1,1):', safe_11.idxmin())

        rows = table.loc[[first, second]].reset_index()
        rows['metric'] = metric
        rows['input_length'] = length
        rows['threshold'] = w
        result.append(rows)

result = pd.concat(result, ignore_index=True)
result = result[['metric', 'input_length', 'model', 'mean', 'std', 'maxdev', 'threshold']]
result.to_csv('analysis/mostart_first_place.csv', index=False)
