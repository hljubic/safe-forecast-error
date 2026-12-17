import glob
import os
import numpy as np
import pandas as pd

# Table 10: the main results with four forms of the local score
#
# Every form is  mean + w * deviation.  The forms differ in the deviation:
#   additive    std + maxdev  (the form used in the paper, alpha = beta = w)
#   one-sided   the same, but only the runs with errors above the mean count
#   euclidean   sqrt(std^2 + maxdev^2)
#   tail        mean of the worst 20% of the runs - mean

forms = ['additive', 'one-sided', 'euclidean', 'tail']


# mean error and the deviation of every form, the runs are on the last axis
def deviations(errors):
    runs = errors.shape[-1]
    mean = errors.mean(axis=-1)
    difference = errors - mean[..., None]

    std = errors.std(axis=-1, ddof=1)
    maxdev = np.abs(difference).max(axis=-1)

    above = np.maximum(difference, 0)
    std_above = np.sqrt((above ** 2).sum(axis=-1) / (runs - 1))
    maxdev_above = above.max(axis=-1)

    worst = int(np.ceil(0.2 * runs))
    tail = np.sort(errors, axis=-1)[..., -worst:].mean(axis=-1) - mean

    return mean, {
        'additive': std + maxdev,
        'one-sided': std_above + maxdev_above,
        'euclidean': np.sqrt(std ** 2 + maxdev ** 2),
        'tail': tail,
    }


# ---------------- example: one run with a lower error ----------------
print('---Errors 0.09, 0.10, 0.10, 0.10, 0.10 against 0.10 in every run, w = 0.5----')
mean, deviation = deviations(np.array([[0.09, 0.10, 0.10, 0.10, 0.10], [0.10, 0.10, 0.10, 0.10, 0.10]]))
for form in forms:
    print(form, np.round(mean + 0.5 * deviation[form], 4))

# ---------------- MoStart, 5 runs ----------------
folder = 'input-sequence-length-ltsf/results'
keys = ['model', 'input_length', 'dataset', 'horizon']

files = sorted(glob.glob(os.path.join(folder, '*', '0[1-5].csv')))
data = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
data['dataset'] = data['model_id'].str.split('_').str[0]
data = data.rename(columns={'seq_len': 'input_length', 'pred_len': 'horizon'})
data = data.sort_values(keys)
print('runs:', len(data))

models = sorted(data['model'].unique())
lengths = [48, 72, 96, 168, 336]

thresholds = []
for metric in ['MSE', 'MAE']:
    # errors[model, input length, dataset, horizon, run]
    errors = data[metric].to_numpy().reshape(6, 5, 6, 4, 5)
    mean, deviation = deviations(errors)

    # average across horizons, then across datasets
    mean = mean.mean(axis=3).mean(axis=2)

    for form in forms:
        dev = deviation[form].mean(axis=3).mean(axis=2)

        for i in range(5):
            # the w at which a model with a lower deviation becomes first
            first = mean[:, i].argmin()
            w = np.full(6, np.inf)
            lower = dev[:, i] < dev[first, i]
            w[lower] = (mean[lower, i] - mean[first, i]) / (dev[first, i] - dev[lower, i])
            thresholds.append({
                'metric': metric,
                'input_length': lengths[i],
                'form': form,
                'first': models[first],
                'replaced_by': models[w.argmin()],
                'threshold': w.min(),
            })

        # which input length has the lowest average score of the six models at w = 1
        score = (mean + dev).mean(axis=0)
        print(metric, form, 'first input length at w = 1:', lengths[score.argmin()])

thresholds = pd.DataFrame(thresholds)
thresholds.to_csv('analysis/other_forms_thresholds.csv', index=False)

print('---Threshold w for the change of the first model----')
print(round(thresholds.pivot(index=['metric', 'input_length'], columns='form', values='threshold')[forms], 3))
print('---Model that becomes first above the threshold----')
print(thresholds.pivot(index=['metric', 'input_length'], columns='form', values='replaced_by')[forms])

# ---------------- CG, 100 runs ----------------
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
print('runs:', len(data))

models = sorted(data['model'].unique())
combinations = [(dataset, horizon) for dataset in datasets for horizon in [96, 192, 336, 720]]
others = [i for i in range(20) if i != combinations.index(('ETTh2', 336))]


def regret(heldout, selected):
    best = heldout.min(axis=0)
    return 100 * (heldout[selected, range(20)] - best) / best


result = []
for metric in ['MSE', 'MAE']:
    # errors[model, combination, run], runs ordered by seed
    errors = data[metric].to_numpy().reshape(4, 20, 100)

    # the first model overall (20 combinations = 5 datasets x 4 horizons)
    mean, deviation = deviations(errors)
    for form in forms:
        for w in [0.5, 1]:
            score = (mean + w * deviation[form]).reshape(4, 5, 4).mean(axis=2).mean(axis=1)
            print(metric, form, 'w =', w, 'first model:', models[score.argmin()])

    # the same splits as in cg_2_heldout.py
    generator = np.random.default_rng(2026)

    for r_sel in [5, 10, 20]:
        for split in range(1000):
            order = generator.permutation(100)
            selection = errors[:, :, order[:r_sel]]
            heldout = errors[:, :, order[r_sel:]]

            mean, deviation = deviations(selection)

            criteria = {'mean error': mean}
            for form in forms:
                criteria[form + ' w=0.5'] = mean + 0.5 * deviation[form]
                criteria[form + ' w=1'] = mean + deviation[form]

            for criterion in criteria:
                selected = criteria[criterion].argmin(axis=0)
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
                })

result = pd.DataFrame(result)
result = result.groupby(['metric', 'criterion', 'R_sel'], sort=False).mean().reset_index()
result.to_csv('analysis/other_forms_heldout.csv', index=False)

table = result[result['R_sel'] == 20].set_index(['metric', 'criterion'])
print('---Regret (%) on held-out runs, R_sel = 20, all 20 combinations----')
print(round(table[['mean_error', 'max_error']], 3))
print('---Regret (%) on held-out runs, R_sel = 20, without ETTh2 at horizon 336----')
print(round(table[['mean_error_without_etth2_336', 'max_error_without_etth2_336']], 3))
