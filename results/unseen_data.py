import numpy as np, pandas as pd

rng = np.random.default_rng(2026)
d = pd.read_csv('data/creditcard.csv')
V = [f'V{i}' for i in range(1, 29)]
lines = []
for label, name in [(1, 'FRAUD'), (0, 'NORMAL')]:
    g = d[d.Class == label]
    mu = g[V].mean().values
    cov = np.cov(g[V].values, rowvar=False)
    la = np.log1p(g['Amount'])
    for n in range(5):
        v = rng.multivariate_normal(mu, cov)
        t = int(rng.integers(0, 172793))
        a = round(float(np.expm1(rng.normal(la.mean(), la.std()))), 2)
        row = [t] + [round(float(x), 6) for x in v] + [a]
        lines.append(f'{name} {n+1}: ' + ','.join(str(x) for x in row))
open('synthetic_10_rows.txt', 'w').write('\n'.join(lines))
print('\n'.join(lines))
