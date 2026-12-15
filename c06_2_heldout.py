import glob
import os
import numpy as np
import pandas as pd

# Table 9: models are selected on a few runs and checked on the remaining (held-out) runs
#
# The 100 runs are split at random 1000 times. On the selection runs one model is
# selected for each of the 20 dataset and horizon combinations. Regret is how much
# worse (in %) the selected model is than the best model on the held-out runs.

folder = 'measuring-deep-learning-performance/results/time_series'
datasets = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather']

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
data = data.sort_values(['model', 'dataset', 'horizon', 'seed'])

combinations = [(dataset, horizon) for dataset in datasets for horizon in [96, 192, 336, 720]]
etth2_336 = combinations.index(('ETTh2', 336))
others = [i for i in range(20) if i != etth2_336]


def regret(heldout, selected):
    best = heldout.min(axis=0)
    return 100 * (heldout[selected, range(20)] - best) / best


result = []
ties = 0
for metric in ['MSE', 'MAE']:
    # errors[model, combination, run], runs ordered by seed
    errors = data[metric].to_numpy().reshape(4, 20, 100)

    # the same seed for both metrics, so both use the same splits
    generator = np.random.default_rng(2026)

    for r_sel in [5, 10, 20]:
        for split in range(1000):
            order = generator.permutation(100)
            selection = errors[:, :, order[:r_sel]]
            heldout = errors[:, :, order[r_sel:]]

            mean = selection.mean(axis=2)
            std = selection.std(axis=2, ddof=1)
            maxdev = np.abs(selection - mean[:, :, None]).max(axis=2)

            criteria = {
                '(0,0)': mean,
                '(0.5,0)': mean + 0.5 * std,
                '(0,0.5)': mean + 0.5 * maxdev,
                '(0.5,0.5)': mean + 0.5 * std + 0.5 * maxdev,
                '(1,1)': mean + std + maxdev,
                'maximum error': selection.max(axis=2),
            }

            for criterion in criteria:
                score = criteria[criterion]
                selected = score.argmin(axis=0)

                lowest = np.sort(score, axis=0)
                ties += (lowest[0] == lowest[1]).sum()

                regret_mean = regret(heldout.mean(axis=2), selected)
                regret_max = regret(heldout.max(axis=2), selected)

                result.append({
                    'metric': metric,
                    'criterion': criterion,
                    'R_sel': r_sel,
                    'mean_error': regret_mean.mean(),
                    'max_error': regret_max.mean(),
                    'mean_error_without_etth2_336': regret_mean[others].mean(),
                    'max_error_without_etth2_336': regret_max[others].mean(),
                    'max_error_etth2_336': regret_max[etth2_336],
                })

print('ties:', ties)

result = pd.DataFrame(result)
result = result.groupby(['metric', 'criterion', 'R_sel'], sort=False).mean().reset_index()
result['etth2_336_share'] = 100 * result['max_error_etth2_336'] / 20 / result['max_error']
result.to_csv('analysis/c06_heldout.csv', index=False)

for r_sel in [5, 10, 20]:
    table = result[result['R_sel'] == r_sel].set_index(['metric', 'criterion'])
    print('---R_sel = ' + str(r_sel) + ', all 20 combinations----')
    print(round(table[['mean_error', 'max_error']], 3))
    print('---R_sel = ' + str(r_sel) + ', without ETTh2 at horizon 336----')
    print(round(table[['mean_error_without_etth2_336', 'max_error_without_etth2_336']], 3))

print('---Share of ETTh2 at horizon 336 in the regret for maximum error, R_sel = 20----')
print(round(result[result['R_sel'] == 20].set_index(['metric', 'criterion'])['etth2_336_share'], 0))
