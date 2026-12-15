import pandas as pd


# SAFE score of one model from its errors in repeated training runs
def safe_score(errors, alpha, beta):
    errors = pd.Series(errors)
    mean = errors.mean()
    std = errors.std()
    maxdev = (errors - mean).abs().max()
    return mean + alpha * std + beta * maxdev


# mean error, standard deviation and maximum absolute deviation
# across the training runs of every group given by keys
def components(data, keys, metric):
    data_mean = data.groupby(keys)[metric].mean()
    data_std = data.groupby(keys)[metric].std()
    data_min = data.groupby(keys)[metric].min()
    data_max = data.groupby(keys)[metric].max()
    data_maxdev = pd.concat([data_mean - data_min, data_max - data_mean], axis=1).max(axis=1)
    return pd.DataFrame({'mean': data_mean, 'std': data_std, 'maxdev': data_maxdev})


# average across horizons within every dataset, then across datasets
def overall(local, keys):
    per_dataset = local.groupby(keys + ['dataset']).mean()
    return per_dataset.groupby(keys).mean()


# With alpha = beta = w the score of a model is mean + w * (std + maxdev).
# The model with the lowest mean error is first at w = 0. A more stable model
# becomes first at the w where the two scores are equal:
#     mean_a + w * (std_a + maxdev_a) = mean_b + w * (std_b + maxdev_b)
# Returns the first model at w = 0, the model that replaces it and the w.
def first_change(models):
    first = models['mean'].idxmin()
    spread = models['std'] + models['maxdev']
    w = (models['mean'] - models['mean'][first]) / (spread[first] - spread)
    w = w[spread < spread[first]]
    if len(w) == 0:
        return first, None, float('inf')
    return first, w.idxmin(), w.min()
