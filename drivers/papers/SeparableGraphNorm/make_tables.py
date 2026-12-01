#!/usr/bin/env python3
"""LaTeX table bodies (tabular environments) for the separable-graph-norm paper, from the run_*.sh summaries.

Usage: make_tables.py RESULTS_DIR OUT_DIR
  RESULTS_DIR contains run_exact_law/, run_spectrum_vs_h/, run_enrichment/, run_accuracy/, run_vlasov4d_weights/,
  each with the summary.txt written by the script of that name.  Writes OUT_DIR/<table>.tex for every summary found.
Standard library only.
"""
import os, re, sys

NORM = {'graph': 'graph', 'separable': r'graph$\oplus$', 'l2': r'$L^2$'}
WEIGHT = {'const': 'constant', 'ts': 'transport-scale', 'inherit': 'inherited'}


def sci(x):
    m, e = f"{x:.1e}".split('e')
    return f"${m}\\cdot10^{{{int(e)}}}$"


def dec(x, nd=3):
    s = f"{x:.{nd}f}"
    return s[1:] if s.startswith('0.') else s


def read(results, name):
    path = os.path.join(results, name, 'summary.txt')
    if not os.path.exists(path):
        return None
    return [l.rstrip('\n') for l in open(path) if l.strip() and not l.startswith('#')]


def exact_law(lines):
    label = {'sq': r'$(0.5,1)$, $(0,1)^2$', 'half': r'$(0.5,1)$, $(0,1)\times(0,\tfrac12)$', 'fast': r'$(2,1)$, $(0,1)^2$',
             'wide': r'$(0.25,1)$, $(0,2)\times(0,1)$', 'diag': r'$(1,1)$, $(0,1)^2$'}
    out = [r'\begin{tabular}{lcccccc}', r'\toprule',
           r'$\bbeta$, domain & $\tau_{\max}$ & $\mu$ & $\alpha=0.1$ & $\alpha=1$ & $\alpha=10$ & $\alpha=100$\\', r'\midrule']
    for l in lines:
        head, rest = l.split('|')
        tag, b, X, T, tau, mu = head.split()
        pairs = re.findall(r'a=\S+: ([0-9.]+) / ([0-9.]+)', rest)
        out.append(f"{label[tag]} & {float(tau):g} & {float(mu):.3f} & " +
                   " & ".join(f"{dec(float(c),4)} / {dec(float(p),4)}" for c, p in pairs) + r'\\')
    out += [r'\bottomrule', r'\end{tabular}']
    return out


def spectrum(lines):
    rows = []
    for l in lines:
        head, rest = l.split('|')
        norm, w = head.split()
        vals = re.findall(r'n=(\d+): (\S+) (\S+)', rest)
        rows.append((norm, w, vals))
    ns = [v[0] for v in rows[0][2]]
    out = [r'\begin{tabular}{l' + 'c' * len(ns) + 'c}', r'\toprule',
           'norm, weight & ' + ' & '.join(f'$n={n}$' for n in ns) + r' & $\lambda_{\max}$, $n=' + ns[-1] + r'$\\', r'\midrule']
    for norm, w, vals in rows:
        out.append(f"{NORM[norm]}, {WEIGHT[w]} & " + ' & '.join(sci(float(v[1])) for v in vals) +
                   f" & {float(vals[-1][2]):.3g}" + r'\\')
    out += [r'\bottomrule', r'\end{tabular}']
    return out


def enrichment(lines):
    data = {}
    gammas = []
    for l in lines:
        head, ideal, ratios = [s.strip() for s in l.split('|')]
        norm, p, g = head.split()
        p = int(p.split('=')[1]); g = g.split('=')[1]
        if g not in gammas:
            gammas.append(g)
        data[(norm, p, g)] = (float(ideal), [float(r) for r in ratios.split()])
    gammas.sort(key=float, reverse=True)   # largest gamma first, as in the small-gamma table
    ps = sorted({k[1] for k in data})
    out = [r'\begin{tabular}{llccccc}', r'\toprule',
           r' & & \multicolumn{5}{c}{dimensionless weight $\gamma=\alpha h^2/|\bbeta|^2$}\\ \cmidrule(l){3-7}',
           r'test norm, $H^1$ order & & ' + ' & '.join(f'${g}$' for g in gammas) + r'\\']
    for norm, dps in [('graph', [1, 2, 3, 4]), ('separable', [1, 2])]:
        for p in ps:
            out.append(r'\midrule')
            out.append(f"{NORM[norm]}, $p={p}$ & ideal $\\lambda_{{\\min}}$ & " +
                       ' & '.join(sci(data[(norm, p, g)][0]) for g in gammas) + r'\\')
            for j, dp in enumerate(dps):
                cells = []
                for g in gammas:
                    r = data[(norm, p, g)][1][j]
                    s = dec(r) if r < 0.9995 else '1.00'
                    cells.append(f'\\textbf{{{s}}}' if r < 0.95 else s)
                out.append(f" & ratio, $\\Delta p={dp}$ & " + ' & '.join(cells) + r'\\')
    out += [r'\bottomrule', r'\end{tabular}']
    return out


def accuracy(lines):
    pulse, smooth, mode = [], [], None
    for l in lines:
        if l.startswith('# pulse'):
            mode = pulse; continue
        if l.startswith('# smooth'):
            mode = smooth; continue
        if mode is not None and l.strip():
            mode.append(l)
    def label(head):
        norm, w, a = head.split()
        if w == 'const':
            return f"{NORM[norm]}, $\\alpha={float(a):g}$"
        return f"{NORM[norm]}, {WEIGHT[w]}"
    pt = [r'\begin{tabular}{lcccccc}', r'\toprule',
          r'norm, weight & base $4\times4$ & $x$ bisected & $t$ bisected & both & both twice & $64\times64$\\', r'\midrule']
    for l in pulse:
        head, rest = l.split('|')
        vals = re.findall(r'\S+: (\S+) \((\S+)\)', rest)
        def cell(e, r):
            e = float(e)
            es = dec(e) if e >= 1e-2 else (dec(e, 4) if e >= 1e-3 else f"{e:.1e}")
            return f"{es} ({float(r):.2f})"
        pt.append(label(head) + ' & ' + ' & '.join(cell(e, r) for e, r in vals) + r'\\')
    pt += [r'\bottomrule', r'\end{tabular}']
    st = [r'\begin{tabular}{lcccc}', r'\toprule',
          r'norm, weight & $n=4$ & $n=8$ & $n=16$ & $n=32$\\', r'\midrule']
    for l in smooth:
        head, rest = l.split('|')
        vals = re.findall(r'n=\d+: (\S+) \((\S+)\)', rest)
        st.append(label(head) + ' & ' + ' & '.join(f"{sci(float(e))} ({float(r):.3f})" for e, r in vals) + r'\\')
    st += [r'\bottomrule', r'\end{tabular}']
    return pt, st


def vlasov4d(lines):
    label = {'grapha1': r'graph, $\alpha=1$', 'grapha1e2': r'graph, $\alpha=10^2$', 'grapha1e4': r'graph, $\alpha=10^4$',
             'graphC0.1': r'graph, transport-scale $C=0.1$', 'graphC1.6': r'graph, transport-scale $C=1.6$',
             'sepC0.1': r'graph$\oplus$, transport-scale $C=0.1$', 'sepC1.6': r'graph$\oplus$, transport-scale $C=1.6$',
             'graphC1.6inh': r'graph, inherited $C=1.6$', 'sepC1.6inh': r'graph$\oplus$, inherited $C=1.6$'}
    out = [r'\begin{tabular}{lccccc}', r'\toprule',
           r'norm, $L^2$ weight & base & $x$ bisected & $t$ bisected & $u_x$ bisected & $u_z$ bisected\\', r'\midrule']
    for l in lines:
        head, rest = l.split('|')
        vals = re.findall(r'\S+=(\S*)', rest)
        out.append(label.get(head.strip(), head.strip()) + ' & ' +
                   ' & '.join(dec(float(v), 4) if v else '--' for v in vals) + r'\\')
    out += [r'\bottomrule', r'\end{tabular}']
    return out


def enrichment_small_gamma(lines):
    """Two tabulars: the small-gamma blocks (shaped as the enrichment table) and the fixed-gamma layer check; and the
    worst graph-norm check (computed dp = 10 over the exact ideal)."""
    main, layers, mode = [], [], None
    for l in lines:
        if l.startswith('# small gamma'):
            mode = main; continue
        if l.startswith('# layers'):
            mode = layers; continue
        if mode is not None and l.strip() and not l.startswith('#'):
            mode.append(l)
    data, gammas, checks = {}, [], {}
    for l in main:
        head, ideal, check, ratios = [x.strip() for x in l.split('|')]
        norm, pp, g = head.split()
        pp = int(pp.split('=')[1]); g = g.split('=')[1]
        if g not in gammas:
            gammas.append(g)
        data[(norm, pp, g)] = (float(ideal), [float(r) for r in ratios.split()])
        if check != '-':
            checks[(norm, pp, g)] = float(check)
    ps = sorted({k[1] for k in data})

    def cell(r):
        s = dec(r) if r < 0.9995 else '1.00'
        return f'\\textbf{{{s}}}' if r < 0.95 else s

    def gexp(g):
        m, e = g.split('e')
        return f'$10^{{{int(e)}}}$' if float(m) == 1 else f'${g}$'

    ng = len(gammas)
    t = [r'\begin{tabular}{ll' + 'c' * ng + '}', r'\toprule',
         r' & & \multicolumn{' + str(ng) + r'}{c}{dimensionless weight $\gamma=\alpha h^2/|\bbeta|^2$}\\ \cmidrule(l){3-' +
         str(2 + ng) + '}',
         r'test norm, $H^1$ order & & ' + ' & '.join(gexp(g) for g in gammas) + r'\\']
    for norm, rows in [('graph', list(range(1, 9))), ('separable', [1, 2])]:
        for pp in ps:
            t.append(r'\midrule')
            if norm == 'graph':
                ideal = ' & '.join(f"{data[(norm, pp, g)][0]:.7f}" for g in gammas)
                t.append(f"{NORM[norm]}, $p={pp}$ & ideal $\\lambda_{{\\min}}$ & " + ideal + r'\\')
            else:
                ideal = ' & '.join(sci(data[(norm, pp, g)][0]) for g in gammas)
                t.append(f"{NORM[norm]}, $p={pp}$ & ideal $\\lambda_{{\\min}}$ & " + ideal + r'\\')
            for dp in rows:
                t.append(f" & ratio, $\\Delta p={dp}$ & " + ' & '.join(cell(data[(norm, pp, g)][1][dp - 1]) for g in gammas) + r'\\')
    t += [r'\bottomrule', r'\end{tabular}']
    lt = [r'\begin{tabular}{llcccccc}', r'\toprule',
          r'$H^1$ order & mesh & $\Delta p=1$ & $2$ & $3$ & $4$ & $5$ & $6$\\', r'\midrule']
    for l in layers:
        head, ideal, check, ratios = [x.strip() for x in l.split('|')]
        checks[('layers', head)] = float(check)
        pp, n = head.split()
        n = n.split('=')[1]
        lt.append(f"${pp}$ & ${n}\\times{n}$ & " + ' & '.join(cell(float(r)) for r in ratios.split()) + r'\\')
    lt += [r'\bottomrule', r'\end{tabular}']
    worst = min(checks.values()) if checks else float('nan')
    return t, lt, worst


def transverse_rate(lines):
    """lambda_min (factor per halving) of the separable norm with a constant weight: rows (p, alpha), columns n; and the
    predicted factor 2^{2p/(p+1)}."""
    rows, ns = [], []
    for l in lines:
        if l.startswith('# lowest mode'):
            break
        if l.startswith('#') or not l.strip():
            continue
        head, rest = [x.strip() for x in l.split('|')]
        p, a = [h.split('=')[1] for h in head.split()]
        vals = re.findall(r'n=(\d+): (\S+) \((\S+)\)', rest)
        for n, _, _ in vals:
            if n not in ns:
                ns.append(n)
        rows.append((p, a, {n: (lam, f) for n, lam, f in vals}))
    ns.sort(key=int)
    out = [r'\begin{tabular}{ll' + 'c' * len(ns) + 'c}', r'\toprule',
           r'$p$ & $\alpha$ & ' + ' & '.join(f'$n={n}$' for n in ns) + r' & $2^{2p/(p+1)}$\\', r'\midrule']
    for p, a, d in rows:
        cells = []
        for n in ns:
            if n in d:
                lam, f = d[n]
                cells.append(sci(float(lam)) + ('' if f == '-' else f' ({f})'))
            else:
                cells.append('--')
        out.append(f'${p}$ & ${a}$ & ' + ' & '.join(cells) + f" & {2 ** (2 * int(p) / (int(p) + 1)):.2f}" + r'\\')
    out += [r'\bottomrule', r'\end{tabular}']
    return out


def preconditioner(lines):
    """Three tabulars: 2D transport-scale kappa (rows b, C; columns p), 2D constant-weight kappa (rows p; columns gamma),
    4D kappa and PCG iterations (rows weight; columns p)."""
    parts, mode = {'ts': [], 'gamma': [], '4D': []}, None
    for l in lines:
        if l.startswith('# ts'):
            mode = 'ts'; continue
        if l.startswith('# gamma'):
            mode = 'gamma'; continue
        if l.startswith('# 4D'):
            mode = '4D'; continue
        if mode and l.strip() and not l.startswith('#'):
            parts[mode].append(l)

    def kap(x):
        x = float(x)
        return f"{x:.3g}" if x < 100 else (f"{x:.0f}" if x < 1e4 else sci(x))

    ts = {}
    for l in parts['ts']:
        head, vals = [x.strip() for x in l.split('|')]
        p, b, C = [h.split('=')[1] for h in head.split()]
        ts[(b, C, p)] = vals.split()[0]
    ps = sorted({k[2] for k in ts}, key=int)
    bs = sorted({k[0] for k in ts}, key=float); cs = sorted({k[1] for k in ts}, key=float)
    t1 = [r'\begin{tabular}{ll' + 'c' * len(ps) + '}', r'\toprule',
          r'$b$ & $C$ & ' + ' & '.join(f'$p={p}$' for p in ps) + r'\\', r'\midrule']
    for b in bs:
        for i, C in enumerate(cs):
            t1.append((f'${b}$' if i == 0 else '') + f' & ${C}$ & ' + ' & '.join(kap(ts[(b, C, p)]) for p in ps) + r'\\')
        if b != bs[-1]:
            t1.append(r'\midrule')
    t1 += [r'\bottomrule', r'\end{tabular}']

    gm, gammas = {}, []
    for l in parts['gamma']:
        head, vals = [x.strip() for x in l.split('|')]
        p, g = [h.split('=')[1] for h in head.split()]
        if g not in gammas:
            gammas.append(g)
        gm[(p, g)] = vals.split()[0]
    def gexp(g):
        if 'e' in g:
            m, e = g.split('e')
            return f'$10^{{{int(e)}}}$' if float(m) == 1 else f'${g}$'
        return f'${g}$'
    t2 = [r'\begin{tabular}{l' + 'c' * len(gammas) + '}', r'\toprule',
          r'$\gamma$ & ' + ' & '.join(gexp(g) for g in gammas) + r'\\', r'\midrule']
    for p in ps:
        t2.append(f'$p={p}$ & ' + ' & '.join(kap(gm[(p, g)]) for g in gammas) + r'\\')
    t2 += [r'\bottomrule', r'\end{tabular}']

    v4, ws = {}, []
    for l in parts['4D']:
        head, vals = [x.strip() for x in l.split('|')]
        p, w = head.split(); p = p.split('=')[1]
        if w not in ws:
            ws.append(w)
        k, itmin, itmax, lmin, lmax = vals.split()
        v4[(w, p)] = (k, itmin, itmax, lmin, lmax)
    wl = {'C1.6': r'transport-scale, $C=1.6$', 'C0.1': r'transport-scale, $C=0.1$',
          'C1.6inh': r'inherited $C=1.6$, one level below'}
    t3 = [r'\begin{tabular}{l' + 'c' * len(ps) + '}', r'\toprule',
          r'$L^2$ weight & ' + ' & '.join(f'$p={p}$' for p in ps) + r'\\', r'\midrule']
    for w in ws:
        t3.append(wl.get(w, w) + ' & ' + ' & '.join(
            f"{kap(v4[(w, p)][0])} ({v4[(w, p)][1]}--{v4[(w, p)][2]})" for p in ps) + r'\\')
    t3 += [r'\bottomrule', r'\end{tabular}']
    return t1, t2, t3


if __name__ == '__main__':
    results, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    def write(name, body):
        with open(os.path.join(outdir, name + '.tex'), 'w') as f:
            f.write(f"% generated by drivers/papers/SeparableGraphNorm/make_tables.py from {name} results; do not edit\n")
            f.write('\n'.join(body) + '\n')
        print('wrote', name)
    for name, fn in [('run_exact_law', exact_law), ('run_spectrum_vs_h', spectrum), ('run_enrichment', enrichment),
                     ('run_vlasov4d_weights', vlasov4d)]:
        lines = read(results, name)
        if lines:
            write(name, fn(lines))
    path = os.path.join(results, 'run_transverse_rate', 'summary.txt')
    if os.path.exists(path):
        write('run_transverse_rate', transverse_rate([l.rstrip('\n') for l in open(path)]))
    path = os.path.join(results, 'run_preconditioner', 'summary.txt')
    if os.path.exists(path):
        t1, t2, t3 = preconditioner([l.rstrip('\n') for l in open(path)])
        write('run_preconditioner_ts', t1)
        write('run_preconditioner_gamma', t2)
        write('run_preconditioner_4d', t3)
    path = os.path.join(results, 'run_enrichment_small_gamma', 'summary.txt')
    if os.path.exists(path):
        t, lt, worst = enrichment_small_gamma([l.rstrip('\n') for l in open(path)])
        write('run_enrichment_small_gamma', t)
        write('run_enrichment_small_gamma_layers', lt)
        print('small gamma: worst graph check (computed dp=10 / exact ideal):', worst)
    path = os.path.join(results, 'run_accuracy', 'summary.txt')
    if os.path.exists(path):
        pulse, smooth = accuracy([l.rstrip('\n') for l in open(path)])
        write('run_accuracy_pulse', pulse)
        write('run_accuracy_smooth', smooth)
