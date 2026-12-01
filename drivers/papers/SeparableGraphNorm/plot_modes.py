#!/usr/bin/env python3
"""Figure of the lowest field-energy eigenmode per test norm and weight (cell means), from SeparableNormTransport2D
--spectrum --modesFile output.  Usage: plot_modes.py OUT.png TITLE=FILE.csv [TITLE=FILE.csv ...]   (needs matplotlib)"""
import csv, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out, panels = sys.argv[1], [a.split('=', 1) for a in sys.argv[2:]]
cols = 3
rows = (len(panels) + cols - 1) // cols
fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
for ax, (title, path) in zip(axs.ravel(), panels):
    pts = [r for r in csv.DictReader(open(path)) if r['mode'] == '0']
    xs = sorted({float(r['x']) for r in pts}); ts = sorted({float(r['t']) for r in pts})
    grid = [[0.0] * len(xs) for _ in ts]
    for r in pts:
        grid[ts.index(float(r['t']))][xs.index(float(r['x']))] = float(r['mean'])
    m = max(abs(v) for row in grid for v in row) or 1.0
    ax.imshow(grid, origin='lower', extent=[0, 1, 0, 1], cmap='RdBu', vmin=-m, vmax=m)
    ax.set_title(f"{title}: $\\lambda$={float(pts[0]['lambda']):.1e}", fontsize=9)
    ax.plot([0, 0.5], [0, 1], 'k--', lw=0.8)
    ax.set_xlabel('x'); ax.set_ylabel('t')
for ax in axs.ravel()[len(panels):]:
    ax.axis('off')
plt.tight_layout()
plt.savefig(out, dpi=150)
print('wrote', out)
