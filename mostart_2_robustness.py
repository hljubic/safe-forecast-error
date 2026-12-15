import glob
import os
import pandas as pd
from safe import components, overall, first_change

# Table 5: does the change of the first model depend on the scale of the errors,
# on one training run or on one dataset

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)

folder = 'input-sequence-length-ltsf/results'
keys = ['model', 'input_length', 'dataset', 'horizon']
by = ['input_length', 'model']
task = ['input_length', 'dataset', 'horizon']
runs = ['01.csv', '02.csv', '03.csv', '04.csv', '05.csv']

files = sorted(glob.glob(os.path.join(folder, '*', '0[1-5].csv')))
data = pd.concat([pd.read_csv(file).assign(run=os.path.basename(file)) for file in files], ignore_index=True)
data['dataset'] = data['model_id'].str.split('_').str[0]
data = data.rename(columns={'seq_len': 'input_length', 'pred_len': 'horizon'})

# the three comparisons from Table 4
result = []
for metric, length in [('MSE', 168), ('MSE', 336), ('MAE', 336)]:
    local = components(data, keys, metric)
    first, second, w = first_change(overall(local, by).loc[length])

    # relative local scores: divide by the average error of the six models
    # (or by the error of the best model) on the same dataset and horizon
    average_error = local['mean'].groupby(task).transform('mean')
    best_error = local['mean'].groupby(task).transform('min')
    w_average = first_change(overall(local.div(average_error, axis=0), by).loc[length])[2]
    w_best = first_change(overall(local.div(best_error, axis=0), by).loc[length])[2]

    # one of the five runs left out
    w_four_runs = []
    w_four_runs_average = []
    w_four_runs_best = []
    for run in runs:
        local_four = components(data[data['run'] != run], keys, metric)
        w_four_runs.append(first_change(overall(local_four, by).loc[length])[2])

        # the same with relative local scores
        average_four = local_four['mean'].groupby(task).transform('mean')
        best_four = local_four['mean'].groupby(task).transform('min')
        w_four_runs_average.append(first_change(overall(local_four.div(average_four, axis=0), by).loc[length])[2])
        w_four_runs_best.append(first_change(overall(local_four.div(best_four, axis=0), by).loc[length])[2])

    # ETTh1: its share in the standard deviation of the first model, and the result without it
    std_per_dataset = local['std'].loc[first, length].groupby('dataset').mean()
    etth1_share = 100 * std_per_dataset['ETTh1'] / std_per_dataset.sum()
    without_etth1 = local.drop('ETTh1', level='dataset')
    first_without, second_without, w_without = first_change(overall(without_etth1, by).loc[length])

    result.append({
        'metric': metric,
        'input_length': length,
        'first': first,
        'second': second,
        'original': w,
        'relative_average': w_average,
        'relative_best': w_best,
        'one_run_out_min': min(w_four_runs),
        'one_run_out_max': max(w_four_runs),
        'one_run_out_average_min': min(w_four_runs_average),
        'one_run_out_average_max': max(w_four_runs_average),
        'one_run_out_best_min': min(w_four_runs_best),
        'one_run_out_best_max': max(w_four_runs_best),
        'etth1_std_share': etth1_share,
        'without_etth1': w_without,
        'without_etth1_second': second_without,
    })

result = pd.DataFrame(result)
result.to_csv('analysis/mostart_robustness.csv', index=False)

print('---Thresholds w----')
print(round(result[['metric', 'input_length', 'first', 'second', 'original', 'relative_average',
                    'relative_best', 'one_run_out_min', 'one_run_out_max']], 3))

print('---One run left out, relative scores----')
print(round(result[['metric', 'input_length', 'one_run_out_average_min', 'one_run_out_average_max',
                    'one_run_out_best_min', 'one_run_out_best_max']], 3))

print('---ETTh1----')
print(round(result[['metric', 'input_length', 'first', 'etth1_std_share', 'without_etth1',
                    'without_etth1_second']], 2))

# all ten comparisons
unchanged_average = 0
unchanged_best = 0
same_first = 0
for metric in ['MSE', 'MAE']:
    local = components(data, keys, metric)
    models = overall(local, by)
    average_error = local['mean'].groupby(task).transform('mean')
    best_error = local['mean'].groupby(task).transform('min')
    models_average = overall(local.div(average_error, axis=0), by)
    models_best = overall(local.div(best_error, axis=0), by)

    for length in [48, 72, 96, 168, 336]:
        if first_change(models_average.loc[length])[2] > 1:
            unchanged_average += 1
        if first_change(models_best.loc[length])[2] > 1:
            unchanged_best += 1

    for run in runs:
        models_four = overall(components(data[data['run'] != run], keys, metric), by)
        for length in [48, 72, 96, 168, 336]:
            five = models.loc[length]
            four = models_four.loc[length]
            safe_five = five['mean'] + 0.5 * five['std'] + 0.5 * five['maxdev']
            safe_four = four['mean'] + 0.5 * four['std'] + 0.5 * four['maxdev']
            if five['mean'].idxmin() == four['mean'].idxmin() and safe_five.idxmin() == safe_four.idxmin():
                same_first += 1

print('---All ten comparisons----')
print('relative (average): first model does not change for w from 0 to 1 in', unchanged_average, 'of 10')
print('relative (best): first model does not change for w from 0 to 1 in', unchanged_best, 'of 10')
print('one run left out: same first model at (0,0) and (0.5,0.5) in', same_first, 'of 50')
