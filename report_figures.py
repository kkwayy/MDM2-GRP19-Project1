"""Report figures: c2(s), w(x), the test set, true vs estimate (smooth, defects), and
why P(correct sign of delta) = Phi(SNR) under a 1% moment-of-inertia error (fig_snr),
plus a LaTeX table of the noise-free shape-only R2 for every test density.

Run from the project folder:  .venv/Scripts/python.exe report_figures.py
Writes PNGs to figures/report/. Densities and formulas match algebraSolutionsv9.ipynb.
Figures carry no titles: captions go in the LaTeX report. Widths are set for an A4
text width (6.3 in), so include them at width=\\textwidth (c2 at 0.7\\textwidth).
"""
import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import quad

OUT = os.path.join('figures', 'report')
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID = '#1f1f1f', '#6b6a66', '#e4e3df'
TRUE_C, EST_C = '#1f1f1f', '#2a78d6'

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8.5,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.edgecolor': MUTED, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.axisbelow': True, 'lines.solid_capstyle': 'round',
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.06,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})

# --- Backus-Gilbert coefficients (closed forms, Section 2 of the notebook) ---
s = np.linspace(0, 1, 1001)
den = 66*s**2 - 105*s + 46
c1 = 4*(6*s - 5)*(9*s - 10) / den
c2 = -12*(14*s**2 - 35*s + 18) / den


def moments(fn, breaks=None):
    # mu1 = M/2pi and mu2 = I/2pi for a density on the unit disc
    m1 = quad(lambda x: fn(x) * x,    0, 1, limit=200, points=breaks)[0]
    m2 = quad(lambda x: fn(x) * x**3, 0, 1, limit=200, points=breaks)[0]
    return m1, m2


def estimate(fn, breaks=None):
    m1, m2 = moments(fn, breaks)
    return c1*m1 + c2*m2


def ring(a, b, depth):
    return lambda x: 1 - depth if a <= x <= b else 1.0


# Same test set as the notebook's "test set" cell; titles written for the report
smooth_tests = [
    ('Uniform (control)',           lambda x: 1.0,                        None),
    (r'$1 + 0.2r$',                 lambda x: 1 + 0.2*x,                  None),
    (r'$1 + 0.2r^2$',               lambda x: 1 + 0.2*x**2,               None),
    (r'$1 + 0.2r^3$',               lambda x: 1 + 0.2*x**3,               None),
    (r'$1 - 0.2r$',                 lambda x: 1 - 0.2*x,                  None),
    (r'$1.2 - 0.2r^2$',             lambda x: 1.2 - 0.2*x**2,             None),
    (r'$1 + 0.2\sin(\pi r)$',       lambda x: 1 + 0.2*np.sin(np.pi*x),    None),
    (r'$1 + 0.1\cos(4\pi r)$',      lambda x: 1 + 0.1*np.cos(4*np.pi*x),  None),
]
defect_tests = [
    ('Porous rim',                  lambda x: 0.8 if x > 0.7 else 1.0,    [0.7]),
    ('Porous core',                 lambda x: 0.8 if x < 0.3 else 1.0,    [0.3]),
    ('Dense inner region',          lambda x: 1.2 if x < 0.5 else 1.0,    [0.5]),
    ('Void 0.20–0.30',              ring(0.20, 0.30, 0.5),                [0.20, 0.30]),
    ('Void 0.45–0.55',              ring(0.45, 0.55, 0.5),                [0.45, 0.55]),
    ('Void 0.65–0.75',              ring(0.65, 0.75, 0.5),                [0.65, 0.75]),
    ('Void 0.80–0.90',              ring(0.80, 0.90, 0.5),                [0.80, 0.90]),
]
PIVOT = 1/np.sqrt(2)


def in_x(label):
    # report notation: the radius in a density formula is the scaled radius x, not r
    return re.sub(r'\$[^$]*\$', lambda m: re.sub(r'(?<![\\A-Za-z])r(?![A-Za-z])', 'x', m.group()), label)


def style_panel(ax, ylim, yticks):
    ax.set_xlim(0, 1); ax.set_ylim(*ylim)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', '0.5', '1'])
    ax.set_yticks(yticks)
    ax.grid(axis='x', visible=False)
    ax.axhline(1, color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)


def mark_pivot(ax, ylim):
    ax.axvline(PIVOT, color=MUTED, lw=0.7, ls='--', zorder=1)
    ax.text(PIVOT - 0.03, ylim[1] - 0.02*(ylim[1] - ylim[0]), r'$1/\sqrt{2}$',
            color=MUTED, fontsize=7.5, ha='right', va='top')


# ------------------------------------------------------------------ c2(s)
fig, ax = plt.subplots(figsize=(4.4, 2.6))
ax.plot(s, c2, color=EST_C, lw=1.8)
ax.axhline(0, color=MUTED, lw=0.7)
i_min, i_max = np.argmin(c2), np.argmax(c2)
for i, xy_text, ha, va in [(i_min, (s[i_min], c2[i_min] - 0.6), 'center', 'top'),
                           (i_max, (s[i_max] - 0.05, c2[i_max]), 'right', 'center')]:
    ax.plot(s[i], c2[i], 'o', ms=5, color=EST_C, mec='white', mew=1.2, zorder=3)
    ax.annotate(f'$s = {s[i]:.3f}$,  $c_2 = {c2[i]:.2f}$', (s[i], c2[i]),
                xytext=xy_text, ha=ha, va=va, fontsize=8, color=INK)
ax.set_xlim(0, 1); ax.set_ylim(-7, 7)
ax.set_xlabel(r'scaled radius $s$'); ax.set_ylabel(r'$c_2(s)$')
ax.grid(axis='x', visible=False)
fig.savefig(os.path.join(OUT, 'fig_c2.png'))
plt.close(fig)
print(f'c2: min {c2[i_min]:.3f} at s={s[i_min]:.3f}, max {c2[i_max]:.3f} at s={s[i_max]:.3f}')

# ------------------------------------------------------------------ weight function w(x)
x = s
w = x**3 - x/2
fig, ax = plt.subplots(figsize=(4.4, 2.6))
BLIND = 0.05                                       # |w| below this counts as a blind region (grey bands)
ax.fill_between(x, -0.25, 0.55, where=np.abs(w) < BLIND, color='#8f8e89', alpha=0.22, lw=0, zorder=0)
ax.axhline(0, color=MUTED, lw=0.7)
ax.fill_between(x, w, 0, where=w < 0, color=EST_C, alpha=0.08, lw=0)
ax.fill_between(x, w, 0, where=w > 0, color=EST_C, alpha=0.18, lw=0)
ax.plot(x, w, color=EST_C, lw=1.8)
x_min = 1/np.sqrt(6)
marks = [(0, 0, 'blind: $x = 0$', (0.03, 0.09), 'left'),
         (PIVOT, 0, r'blind: $x = 1/\sqrt{2}$', (PIVOT - 0.03, 0.09), 'right'),
         (x_min, x_min**3 - x_min/2, r'$-0.136$ at $x = 1/\sqrt{6}$', (x_min, -0.2), 'center'),
         (1, 0.5, '$0.5$ at the rim', (0.96, 0.5), 'right')]
for xm, ym, label, xy_text, ha in marks:
    ax.plot(xm, ym, 'o', ms=5, color=EST_C, mec='white', mew=1.2, zorder=3, clip_on=False)
    ax.annotate(label, (xm, ym), xytext=xy_text, ha=ha, va='center', fontsize=8, color=INK)
ax.text(0.35, -0.065, r'$w < 0$', color=MUTED, fontsize=8, ha='center', va='center')
ax.text(0.91, 0.08, r'$w > 0$', color=MUTED, fontsize=8, ha='center', va='center')
ax.set_xlim(0, 1); ax.set_ylim(-0.25, 0.55)
ax.set_xlabel(r'scaled radius $x$'); ax.set_ylabel(r'$w(x) = x^3 - \frac{1}{2}x$')
ax.grid(axis='x', visible=False)
fig.savefig(os.path.join(OUT, 'fig_w.png'))
plt.close(fig)

# ------------------------------------------------------------------ test set
fig = plt.figure(figsize=(6.3, 6.6), layout='constrained')
top, bottom = fig.subfigures(2, 1, hspace=0.04)
groups = [(top, smooth_tests, 'Smooth profiles', (0.75, 1.25), [0.8, 1.0, 1.2]),
          (bottom, defect_tests, 'Defects (uniform disc with one flaw)', (0.4, 1.3), [0.5, 0.75, 1.0, 1.25])]
for sub, tests, label, ylim, yticks in groups:
    axs = sub.subplots(2, 4, sharex=True, sharey=True)
    for ax, (name, fn, _) in zip(axs.flat, tests):
        style_panel(ax, ylim, yticks)
        ax.plot(s, [fn(x) for x in s], color=TRUE_C, lw=1.4, zorder=2)
        ax.set_title(in_x(name), pad=3)
        if '0.65' in name:
            mark_pivot(ax, ylim)
    for ax in list(axs.flat)[len(tests):]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel(r'$\tilde\rho(x)$')
    for ax in axs[-1]:
        ax.set_xlabel(r'scaled radius $x$')
    if len(tests) < 8:   # the panel above the empty slot needs its own x labels
        axs[0, -1].tick_params(labelbottom=True); axs[0, -1].set_xlabel(r'scaled radius $x$')
    sub.suptitle(label, x=0.01, ha='left', fontsize=9.5, fontweight='bold', color=INK)
fig.savefig(os.path.join(OUT, 'fig_test_set.png'))
plt.close(fig)

# ------------------------------------------------------------------ true vs estimate
def plot_estimates(tests, ylim, yticks, filename):
    # 2x4 grid; the legend goes in the empty eighth panel, or above the grid if all 8 are used
    fig, axs = plt.subplots(2, 4, figsize=(6.3, 3.5), sharex=True, sharey=True, layout='constrained')
    for ax, (name, fn, br) in zip(axs.flat, tests):
        style_panel(ax, ylim, yticks)
        ax.plot(s, [fn(x) for x in s], color=TRUE_C, lw=1.4, zorder=2, label=r'true density $\tilde\rho(x)$')
        ax.plot(s, estimate(fn, br), color=EST_C, lw=1.8, zorder=3, label=r'estimate $\hat\rho(s)$')
        ax.set_title(in_x(name), pad=3)
        if '0.65' in name:
            mark_pivot(ax, ylim)
    handles, labels = axs.flat[0].get_legend_handles_labels()
    for ax in axs[:, 0]:
        ax.set_ylabel('density')
    if len(tests) < 8:
        leg_ax = axs.flat[-1]
        leg_ax.axis('off')
        leg_ax.legend(handles, labels, loc='center', frameon=False, handlelength=2.2)
        for ax in axs[-1, :len(tests) - 4]:
            ax.set_xlabel(r'scaled radius $x$')
        axs[0, -1].tick_params(labelbottom=True); axs[0, -1].set_xlabel(r'scaled radius $x$')
    else:
        fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False, handlelength=2.2)
        for ax in axs[-1]:
            ax.set_xlabel(r'scaled radius $x$')
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


plot_estimates(smooth_tests, (0.75, 1.25), [0.8, 1.0, 1.2], 'fig_smooth_estimate.png')
plot_estimates(defect_tests, (0.4, 1.3), [0.5, 0.75, 1.0, 1.25], 'fig_defects_estimate.png')


# ------------------------------------------------------------------ sign of delta under noise (Section 6.6)
SIGMA_M, SIGMA_I, N_TRIALS = 1e-4, 0.01, 2000     # mass 0.01%, trifilar pendulum 1%
RIGHT_FILL, WRONG_FILL, HIST_C = '#c6dcf5', '#f8c9b4', '#8f8e89'   # light blue, light orange, grey


def plot_snr(cases, filename, figsize):
    # Measured delta ~ N(delta, sigma_delta^2): the area on the correct side of 0 is Phi(SNR)
    from scipy.stats import norm
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    rng = np.random.default_rng(2026)
    fig, axs = plt.subplots(1, len(cases), figsize=figsize, layout='constrained', squeeze=False)
    axs = axs[0]
    print(f'{"density":24s} {"delta":>10s} {"sigma_delta":>12s} {"SNR":>7s} {"Phi(SNR)":>9s} {"simulated":>10s}')
    for ax, (title, fn, br) in zip(axs, cases):
        m1, m2 = moments(fn, br)
        delta = m2 - m1/2
        sd = np.sqrt((m2*SIGMA_I)**2 + (0.5*m1*SIGMA_M)**2)
        snr = abs(delta) / sd
        p = norm.cdf(snr)
        m1_meas = m1 * (1 + SIGMA_M*rng.standard_normal(N_TRIALS))
        m2_meas = m2 * (1 + SIGMA_I*rng.standard_normal(N_TRIALS))
        d_meas = m2_meas - m1_meas/2
        sim = np.mean(np.sign(d_meas) == np.sign(delta))
        print(f'{title:24s} {delta:10.6f} {sd:12.6f} {snr:7.3f} {100*p:8.1f}% {100*sim:9.1f}%')

        xs = np.linspace(delta - 4*sd, delta + 4*sd, 801)
        pdf = norm.pdf(xs, delta, sd)
        correct = xs*np.sign(delta) > 0
        ax.fill_between(xs, pdf, where=correct, color=RIGHT_FILL, lw=0, zorder=1)
        ax.fill_between(xs, pdf, where=~correct, color=WRONG_FILL, lw=0, zorder=1)
        heights, _, _ = ax.hist(d_meas, bins=40, range=(xs[0], xs[-1]), density=True,
                                histtype='step', color=HIST_C, lw=0.8, zorder=2)
        ax.plot(xs, pdf, color=INK, lw=1.4, zorder=3)
        peak = max(pdf.max(), heights.max())
        ax.axvline(0, color=MUTED, lw=0.9, zorder=2.5)
        ax.axvline(delta, color=INK, lw=0.9, ls='--', zorder=2.5)
        y_arrow = 1.12*peak                                 # above the curve and the histogram
        ax.annotate('', xy=(delta, y_arrow), xytext=(0, y_arrow),
                    arrowprops=dict(arrowstyle='<->', color=INK, lw=0.8, shrinkA=0, shrinkB=0,
                                    mutation_scale=7))
        if abs(delta) > 0.15*(xs[-1] - xs[0]):              # room above the arrow, between the lines
            ax.text(delta/2, y_arrow + 0.05*peak, f'SNR = {snr:.2f}', ha='center', va='bottom', fontsize=8)
        else:                                               # short arrow: label to its right, clear of the lines
            ax.text(max(0, delta) + 0.03*(xs[-1] - xs[0]), y_arrow, f'SNR = {snr:.2f}',
                    ha='left', va='center', fontsize=8)
        ax.text(0.98, 0.98, f'$\\Phi$(SNR) = {100*p:.1f}%\nsimulated {100*sim:.1f}%',
                transform=ax.transAxes, ha='right', va='top', fontsize=8, linespacing=1.4)
        ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(0, 1.6*peak)
        ax.set_yticks([]); ax.spines['left'].set_visible(False)
        ax.grid(False)
        ax.ticklabel_format(axis='x', style='plain', useOffset=False)
        ax.set_xlabel(r'measured $\delta$')
        ax.set_title(title)
    handles = [Patch(color=RIGHT_FILL, label='correct sign'),
               Patch(color=WRONG_FILL, label='wrong sign'),
               Line2D([], [], color=INK, lw=1.4, label=r'model $N(\delta, \sigma_\delta^2)$'),
               Line2D([], [], color=HIST_C, lw=0.8, label=f'{N_TRIALS} simulated measurements'),
               Line2D([], [], color=INK, lw=0.9, ls='--', label=r'true $\delta$')]
    fig.legend(handles=handles, loc='outside lower center', ncol=5 if len(cases) > 1 else 3,
               frameon=False, handlelength=1.6, columnspacing=1.2)
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


assert smooth_tests[1][0] == r'$1 + 0.2r$'
plot_snr([(r'$1 + 0.2x$', *smooth_tests[1][1:])], 'fig_snr.png', figsize=(4.6, 3.2))


# ------------------------------------------------------------------ Phi(SNR) against sigma_I (Results 5.2)
INSTRUMENTS = [('Commercial', 0.001), ('Torsion\npendulum', 0.002),
               ('Trifilar pendulum\n(main case)', 0.01), ('Poorly\ncontrolled', 0.045)]
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']    # categorical order, validated
MARKERS = ['o', 's', '^', 'D', 'v']


def plot_snr_instruments(cases, filename):
    # P(estimate points the right way) = Phi(|delta| / sigma_delta), as sigma_I varies (3.3, (36)-(37))
    from scipy.stats import norm
    sigma_I = np.logspace(-3, np.log10(0.05), 300)
    fig, ax = plt.subplots(figsize=(6.3, 3.3), layout='constrained')
    ax.axhline(50, color=MUTED, lw=0.8, ls=':')
    ax.text(1.4, 47.5, 'coin flip (50%)', color=MUTED, fontsize=7.5, va='center')
    for _, sI in INSTRUMENTS:
        ax.axvline(100*sI, color=GRID, lw=0.9, zorder=0)
    print(f'{"density":24s}' + ''.join(f'{100*sI:>8g}%' for _, sI in INSTRUMENTS))
    for (label, fn, br), colour, marker in zip(cases, SERIES, MARKERS):
        m1, m2 = moments(fn, br)
        delta = m2 - m1/2
        prob = lambda sI: 100*norm.cdf(abs(delta) / np.sqrt((m2*sI)**2 + (0.5*m1*SIGMA_M)**2))
        ax.plot(100*sigma_I, prob(sigma_I), color=colour, lw=1.8, zorder=2)
        at = np.array([sI for _, sI in INSTRUMENTS])
        ax.plot(100*at, prob(at), marker, color=colour, ms=5, mec='white', mew=0.8, ls='none', zorder=3)
        ax.plot([], [], color=colour, lw=1.8, marker=marker, ms=5, mec='white', mew=0.8, label=in_x(label))
        print(f'{label:24s}' + ''.join(f'{prob(sI):8.1f}%' for _, sI in INSTRUMENTS))
    ax.set_xscale('log')
    ax.set_xlim(100*sigma_I[0], 100*sigma_I[-1]); ax.set_ylim(45, 102)
    ax.set_xticks([100*sI for _, sI in INSTRUMENTS])
    ax.set_xticklabels([f'{100*sI:g}%\n{name}' for name, sI in INSTRUMENTS], fontsize=7.5)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r'moment-of-inertia error $\sigma_I$')
    ax.set_ylabel('estimate points the\nright way (%)')
    ax.grid(axis='x', visible=False)
    fig.legend(loc='outside upper center', ncol=5, frameon=False, fontsize=8,
               handlelength=1.8, columnspacing=1.0)
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


assert defect_tests[0][0] == 'Porous rim' and defect_tests[1][0] == 'Porous core'
assert smooth_tests[7][0] == r'$1 + 0.1\cos(4\pi r)$' and defect_tests[5][0] == 'Void 0.65–0.75'
plot_snr_instruments([('Porous rim',             *defect_tests[0][1:]),
                      (r'$1 + 0.2r$',            *smooth_tests[1][1:]),
                      ('Porous core',            *defect_tests[1][1:]),
                      (r'$1 + 0.1\cos(4\pi r)$', *smooth_tests[7][1:]),
                      ('Void ring 0.65–0.75',    *defect_tests[5][1:])],
                     'fig_snr_instruments.png')


# ------------------------------------------------------------------ table: shape-only R2 (noise-free)
def shape_r2(fn, br):
    # Same definition as score() in the notebook: subtract each curve's own mean, then 1 - MSE/Var
    true_vals = np.array([fn(x) for x in s])
    est = estimate(fn, br)
    var = np.mean((true_vals - true_vals.mean())**2)
    if var == 0:
        return None
    return 1 - np.mean(((est - est.mean()) - (true_vals - true_vals.mean()))**2) / var


rows = [r'\begin{tabular}{lr}', r'\toprule',
        r'Density profile & Shape-only $R^2$ \\', r'\midrule']
for group, tests in [('Smooth profiles', smooth_tests), ('Defects', defect_tests)]:
    rows.append(rf'\multicolumn{{2}}{{l}}{{\textit{{{group}}}}} \\')
    for name, fn, br in tests:
        r2 = shape_r2(fn, br)
        value = '--' if r2 is None else f'${r2:.3f}$'   # 3 dp, as in the notebook tables
        print(f'{name:28s} {"--" if r2 is None else f"{r2:.3f}"}')
        rows.append(rf'\quad {name.replace("–", "--")} & {value} \\')
    if group == 'Smooth profiles':
        rows.append(r'\addlinespace')
rows += [r'\bottomrule', r'\end{tabular}']

table = '\n'.join([
    '% Generated by report_figures.py. Needs \\usepackage{booktabs}.',
    r'\begin{table}[ht]',
    r'\centering',
    r'\caption{Shape-only $R^2$ of the noise-free Backus--Gilbert estimate for each test density: '
    r"$1 - \mathrm{MSE}/\mathrm{Var}(\rho)$ after subtracting each curve's own mean, "
    r'so only the radial shape is scored. 1 is a perfect shape, 0 is no better than a flat line. '
    r'Undefined for the uniform control, which has no shape to recover.}',
    r'\label{tab:shape-scores}',
    *rows,
    r'\end{table}', ''])
with open(os.path.join(OUT, 'table_shape_scores.tex'), 'w', encoding='utf-8') as f:
    f.write(table)
print('written to', OUT)
