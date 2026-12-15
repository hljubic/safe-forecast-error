import glob
import os
import pandas as pd
from safe import components, overall

# Table 6: overall scores of the six models at input length 96

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)

folder = 'input-sequence-length-ltsf/results'
weights = [(0.5, 0), (0, 0.5), (0.5, 0.5), (1, 1), (0.2, 0.8), (0.8, 0.2)]

files = sorted(glob.glob(os.path.join(folder, '*', '0[1-5].csv')))
data = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
data['dataset'] = data['model_id'].str.split('_').str[0]
data = data.rename(columns={'seq_len': 'input_length', 'pred_len': 'horizon'})
data = data[data['input_length'] == 96]

for metric in ['MSE', 'MAE']:
    local = components(data, ['model', 'dataset', 'horizon'], metric)
    models = overall(local, ['model'])

    scores = models.sort_values('mean')
    for alpha, beta in weights:
        name = 'SAFE(' + str(alpha) + ',' + str(beta) + ')'
        scores[name] = scores['mean'] + alpha * scores['std'] + beta * scores['maxdev']
    ranks = scores.drop(columns=['std', 'maxdev']).rank().astype(int)

    print('---' + metric + ' scores----')
    print(round(scores, 4))
    print('---' + metric + ' ranks----')
    print(ranks)

    # w at which TimeMixer and iTransformer have the same score
    a = models.loc['TimeMixer']
    b = models.loc['iTransformer']
    w = (b['mean'] - a['mean']) / ((a['std'] + a['maxdev']) - (b['std'] + b['maxdev']))
    print('TimeMixer = iTransformer at w =', round(w, 3))

    scores.to_csv('analysis/mostart_length_96_' + metric + '.csv')
