import pandas as pd
from safe import safe_score

# Worked example from the paper (Table 2). The errors are made up for illustration.
errors_a = [0.08, 0.09, 0.10, 0.11, 0.12]
errors_b = [0.108, 0.108, 0.108, 0.108, 0.108]

a = pd.Series(errors_a)
b = pd.Series(errors_b)

print('---Components----')
print('A', round(a.mean(), 5), round(a.std(), 5), round((a - a.mean()).abs().max(), 5))
print('B', round(b.mean(), 5), round(b.std(), 5), round((b - b.mean()).abs().max(), 5))

print('---SAFE----')
for alpha, beta in [(0, 0), (0.2, 0.2), (0.25, 0.25), (0.2, 0.8), (0.5, 0.5), (0.8, 0.2), (1, 1)]:
    safe_a = safe_score(errors_a, alpha, beta)
    safe_b = safe_score(errors_b, alpha, beta)
    print(alpha, beta, 'A:', round(safe_a, 5), 'B:', round(safe_b, 5))
