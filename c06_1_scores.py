import glob
import os
import pandas as pd
from safe import components, overall, first_change

# Table 8: overall scores of the four models with 100 training runs

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)

folder = 'measuring-deep-learning-performance/results/time_series'
datasets = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather']
keys = ['model', 'dataset', 'horizon']
task = ['dataset', 'horizon']
weights = [(0.5, 0.5), (0, 1), (1, 1), (0.2, 0.8), (0.8, 0.2)]

# one file per model, dataset and horizon, 100 rows = 100 training runs
# file name: <model>_<dataset>_96_<horizon>_0_100.csv
frames = []
for file in sorted(glob.glob(os.path.join(folder, '*_96_*_0_100.csv'))):
    name = os.path.basename(file).split('_')
    frame = pd.read_csv(file)
    frame['model'] = name[0]
    frame['dataset'] = name[1]
    frames.append(frame)
data = pd.concat(frames, ignore_index=True)
data = data[data['dataset'].isin(datasets)]
data = data.rename(columns={'mse': 'MSE', 'mae': 'MAE'})
print('runs:', len(data))

for metric in ['MSE', 'MAE']:
    local = components(data, keys, metric)
    models = overall(local, ['model'])

    scores = models.sort_values('mean')
    scores['ratio'] = scores['maxdev'] / scores['std']
    for alpha, beta in weights:
        name = 'SAFE(' + str(alpha) + ',' + str(beta) + ')'
        scores[name] = scores['mean'] + alpha * scores['std'] + beta * scores['maxdev']
    ranks = scores.drop(columns=['std', 'maxdev', 'ratio']).rank().astype(int)

    print('---' + metric + ' scores----')
    print(round(scores, 4))
    print('---' + metric + ' ranks----')
    print(ranks)
    scores.to_csv('analysis/c06_scores_' + metric + '.csv')

    # relative local scores: TSMixer stays first if the threshold is above 1
    average_error = local['mean'].groupby(task).transform('mean')
    best_error = local['mean'].groupby(task).transform('min')
    first, second, w = first_change(overall(local.div(average_error, axis=0), ['model']))
    print('relative (average): first', first, ', threshold', w)
    first, second, w = first_change(overall(local.div(best_error, axis=0), ['model']))
    print('relative (best): first', first, ', threshold', w)

    # maxdev / std in the 80 configurations
    print('---' + metric + ' maxdev / std----')
    print(round((local['maxdev'] / local['std']).describe(), 1))

    # best model for every dataset and horizon: by mean error, with std only, with maxdev only
    best_mean = local['mean'].groupby(task).idxmin()
    best_std = (local['mean'] + 0.5 * local['std']).groupby(task).idxmin()
    best_maxdev = (local['mean'] + 0.5 * local['maxdev']).groupby(task).idxmin()
    print('std at weight 0.5 changes the best model in', (best_std != best_mean).sum(), 'of 20 combinations')
    print('maxdev at weight 0.5 changes the best model in', (best_maxdev != best_mean).sum(), 'of 20 combinations')

# ETTh2, horizon 336
etth2 = data[(data['dataset'] == 'ETTh2') & (data['horizon'] == 336)]
print('---ETTh2, horizon 336, MSE----')
print(round(etth2.groupby('model')['MSE'].mean(), 4))
print('two highest NLinear runs:', round(etth2[etth2['model'] == 'NLinear']['MSE'].nlargest(2), 3).tolist())
