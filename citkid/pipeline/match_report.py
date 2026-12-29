"""
Report of a resonance match (``res_match{m}``, 2x_match_resonances.py):
how the resonances of a sweep of this store pair with those of another
sweep (usually the same device in an earlier cooldown), and how their
fitted fr, Qi and Qc changed.

- ``match_table``: one row per one-to-one pair, and one per resonance of
  any other group (found in one sweep only, or two resonances matched
  to one), with both sweeps' full sweep fits;
- ``match_summary``: the counts, match rates and medians;
- ``plot_match_changes``, ``plot_match_quality``: the figures;
- ``summary_text``: the text;
- ``resonator_view``: each resonance's match, for the resonator table
  and pages.

A resonance's fit values come from the full sweep fit its resonator list
was made from (``source``), the row whose list frequency
(``full_sweep.resonator_list``) is the list's (within 1 Hz).
"""
import os
import numpy as np
import pandas as pd
from .. import daq_layout as dl
from ..vna.full_sweep import parameter_masks
from . import report as treport

FIT_COLUMNS = ('fr', 'fr_err', 'Qi', 'Qi_err', 'Qc', 'Qc_err')
VALID_COLUMNS = ('valid_fr', 'valid_Qi', 'valid_Qc')
FREQ_TOL_HZ = 1.
ONE_TO_ONE = 'one-to-one'
ONLY_THIS = 'only this sweep'
ONLY_OTHER = 'only other sweep'

def _fit_values(root, res_name, fres_list):
    """
    Read the full sweep fit values of a resonator list's resonances.

    Parameters:
    root (zarr.Group): the store root.
    res_name (str): the resonator list (``resonators{k}``).
    fres_list (np.array): the list frequencies the match saved, Hz (one
        per res_idx, in res_idx order).

    Returns:
    values (dict): ``FIT_COLUMNS`` and ``VALID_COLUMNS``, one value per
        resonance (NaN and False where no fit row matches).
    source (str or None): the fit group, or None if the list names none
        in the store.
    """
    n = len(fres_list)
    out = {c: np.full(n, np.nan) for c in FIT_COLUMNS}
    out.update({c: np.zeros(n, bool) for c in VALID_COLUMNS})
    res = root.get(res_name)
    source = None if res is None else res.attrs.get('source')
    if not source or source not in root or 'fr' not in root[source]:
        return out, None
    fit = root[source]
    fr, fin = fit['fr'][:], fit['fres_input'][:]
    if all(c in fit for c in VALID_COLUMNS):
        valid = {c: np.asarray(fit[c][:], bool) for c in VALID_COLUMNS}
    else:
        valid = parameter_masks(fit['fit_status'][:], fit['flags'][:])
    # The list frequency of each fit row, as resonator_list makes it
    flist = np.where(valid['valid_fr'] & np.isfinite(fr), fr, fin)
    order = np.argsort(flist, kind = 'stable')
    fs = flist[order]
    j = np.clip(np.searchsorted(fs, fres_list), 1, max(1, len(fs) - 1))
    j = np.where(np.abs(fs[j] - fres_list) < np.abs(fs[j - 1] - fres_list),
                 j, j - 1) if len(fs) > 1 else np.zeros(n, int)
    found = np.abs(fs[j] - fres_list) <= FREQ_TOL_HZ
    rows = order[j]
    for c in FIT_COLUMNS:
        if c in fit:
            v = np.asarray(fit[c][:], float)
            out[c] = np.where(found, v[rows], np.nan)
    for c in VALID_COLUMNS:
        out[c] = found & valid[c][rows]
    # A valid value is also finite (and a Q positive)
    out['valid_fr'] &= np.isfinite(out['fr'])
    for q in ('Qi', 'Qc'):
        with np.errstate(invalid = 'ignore'):
            out[f'valid_{q}'] &= np.isfinite(out[q]) & (out[q] > 0)
    return out, source

def open_other(root, grp):
    """
    Open the store a match refers to: the saved path, or, when that
    path does not open here (a store matched on another computer), the
    store of the same name in the other cooldown's folder beside this
    store's (``<data dir>/<other cooldown>/<name>``).

    Parameters:
    root (zarr.Group): this store's root.
    grp (zarr.Group): the ``res_match{m}`` group.

    Returns:
    other (zarr.Group or None): the other store's root (this one when
        the match is within this store); None if it cannot be opened.
    path (str): the path tried first.
    """
    path = str(grp.attrs.get('other_store') or '')
    if not path:
        return root, ''
    tries = [path]
    here = getattr(root.store, 'root', None)
    cooldown = grp.attrs.get('other_cooldown')
    if here is not None and cooldown:
        name = path.replace('\\', '/').rstrip('/').split('/')[-1]
        data_dir = os.path.dirname(os.path.dirname(str(here).rstrip('/\\')))
        tries.append(os.path.join(data_dir, str(cooldown), name))
    for p in tries:
        if os.path.exists(p):
            try:
                return dl.open_store(p), path
            except (ValueError, OSError, KeyError):
                continue
    return None, path

def match_table(root, grp):
    """
    Tabulate a resonance match with both sweeps' fit values.

    Parameters:
    root (zarr.Group): this store's root.
    grp (zarr.Group): the ``res_match{m}`` group.

    Returns:
    table (pd.DataFrame): one row per one-to-one pair and one per
        resonance of every other group: ``group``, ``match``
        (``ONE_TO_ONE``, ``ONLY_THIS``, ``ONLY_OTHER``, or 'n:m' for n
        resonances of this sweep matched to m of the other),
        ``ambiguous`` (the matcher flagged the group), ``res_idx``,
        ``res_idx_other`` (-1 where none), ``fres`` (this sweep's list
        frequency, else the other's; the plots' x), then ``fr``,
        ``fr_err``, ``Qi``, ``Qi_err``, ``Qc``, ``Qc_err`` and their
        ``valid_*`` flags for this sweep, the same with ``_other`` for
        the other sweep, and for one-to-one pairs ``df_f`` ((fr -
        fr_other) / fr_other), ``Qi_ratio``, ``Qc_ratio`` (this /
        other) and ``Qi_pull``, ``Qc_pull`` (the change in units of the
        combined fit error); NaN where either fit is not valid.
    """
    g1, g2 = grp['group_ids1'][:], grp['group_ids2'][:]
    r1, r2 = grp['res_idx1'][:], grp['res_idx2'][:]
    f1, f2 = grp['fres1'][:], grp['fres2'][:]
    amb = set(int(v) for v in grp['ambiguous_groups'][:]) \
        if 'ambiguous_groups' in grp else set()
    other, _ = open_other(root, grp)
    # The matcher used resonators{k} of each sweep vna{k}
    res2 = dl.set_name(int(grp.attrs.get('other_sweep', 0)),
                       dl.RESONATORS_PREFIX)
    v1, _ = _fit_values(root, grp.attrs.get('resonators', ''), f1)
    if other is None:
        v2 = {c: np.full(len(f2), np.nan) for c in FIT_COLUMNS}
        v2.update({c: np.zeros(len(f2), bool) for c in VALID_COLUMNS})
    else:
        v2, _ = _fit_values(other, res2, f2)
    rows = []

    def row(gid, match, i1, i2):
        """
        One table row: resonance i1 of this sweep and i2 of the other
        (None where absent).
        """
        d = dict(group = int(gid), match = match, ambiguous = int(gid) in amb,
                 res_idx = -1 if i1 is None else int(r1[i1]),
                 res_idx_other = -1 if i2 is None else int(r2[i2]),
                 fres = float(f1[i1] if i1 is not None else f2[i2]))
        for c in FIT_COLUMNS:
            d[c] = np.nan if i1 is None else v1[c][i1]
        for c in VALID_COLUMNS:
            d[c] = False if i1 is None else bool(v1[c][i1])
        for c in FIT_COLUMNS:
            d[c + '_other'] = np.nan if i2 is None else v2[c][i2]
        for c in VALID_COLUMNS:
            d[c + '_other'] = False if i2 is None else bool(v2[c][i2])
        return d

    for gid in np.union1d(g1, g2):
        i1 = np.flatnonzero(g1 == gid)
        i2 = np.flatnonzero(g2 == gid)
        if len(i1) == 1 and len(i2) == 1:
            rows.append(row(gid, ONE_TO_ONE, i1[0], i2[0]))
            continue
        match = ONLY_THIS if not len(i2) else ONLY_OTHER if not len(i1) \
            else f'{len(i1)}:{len(i2)}'
        rows.extend(row(gid, match, i, None) for i in i1)
        rows.extend(row(gid, match, None, i) for i in i2)
    table = pd.DataFrame(rows)
    one = (table['match'] == ONE_TO_ONE).to_numpy()
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        ok = one & table['valid_fr'] & table['valid_fr_other']
        table['df_f'] = np.where(ok, (table['fr'] - table['fr_other'])
                                 / table['fr_other'], np.nan)
        for q in ('Qi', 'Qc'):
            ok = one & table[f'valid_{q}'] & table[f'valid_{q}_other']
            table[f'{q}_ratio'] = np.where(
                ok, table[q] / table[f'{q}_other'], np.nan)
            err = np.hypot(table[f'{q}_err'], table[f'{q}_err_other'])
            table[f'{q}_pull'] = np.where(
                ok & (err > 0), (table[q] - table[f'{q}_other']) / err,
                np.nan)
    return table.sort_values('fres', kind = 'stable').reset_index(drop = True)

def match_summary(table, grp):
    """
    Count a match's groups and summarize the changes of its one-to-one
    pairs.

    Parameters:
    table (pd.DataFrame): ``match_table`` output.
    grp (zarr.Group): the ``res_match{m}`` group.

    Returns:
    summary (dict): ``n_this``, ``n_other`` (resonances of each sweep),
        ``counts`` (match: groups), ``n_ambiguous``, ``rate_this``,
        ``rate_other`` (fraction of each sweep's resonances matched one
        to one), ``offset_hz`` (the matcher's frequency offset of the
        other sweep), and per quantity (``df_f``, ``Qi_ratio``,
        ``Qc_ratio``) its ``n``, ``median``, ``p16``, ``p84``; per pull
        (``Qi_pull``, ``Qc_pull``) its ``n`` and ``frac_3sigma``
        (fraction above 3).
    """
    n_this = int(grp['res_idx1'].shape[0])
    n_other = int(grp['res_idx2'].shape[0])
    groups = table.drop_duplicates('group')
    counts = groups['match'].value_counts().to_dict()
    n11 = int(counts.get(ONE_TO_ONE, 0))
    offset = grp['res_matcher_ds2_f_offset'][:] \
        if 'res_matcher_ds2_f_offset' in grp else []
    out = dict(n_this = n_this, n_other = n_other,
               counts = {str(k): int(v) for k, v in counts.items()},
               n_ambiguous = int(groups['ambiguous'].sum()),
               rate_this = n11 / n_this if n_this else np.nan,
               rate_other = n11 / n_other if n_other else np.nan,
               offset_hz = float(offset[0]) if len(offset) else None)
    for c in ('df_f', 'Qi_ratio', 'Qc_ratio'):
        v = table[c].to_numpy(dtype = float)
        v = v[np.isfinite(v)]
        out[c] = dict(n = int(len(v)),
                      median = float(np.median(v)) if len(v) else np.nan,
                      p16 = float(np.percentile(v, 16)) if len(v) else np.nan,
                      p84 = float(np.percentile(v, 84)) if len(v) else np.nan)
    for c in ('Qi_pull', 'Qc_pull'):
        v = table[c].to_numpy(dtype = float)
        v = v[np.isfinite(v)]
        out[c] = dict(n = int(len(v)), frac_3sigma = float(
            np.mean(np.abs(v) > 3)) if len(v) else np.nan)
    return out

def summary_text(summary, grp):
    """
    Describe a match in a few lines, for the report.

    Parameters:
    summary (dict): ``match_summary`` output.
    grp (zarr.Group): the ``res_match{m}`` group.

    Returns:
    text (str): the description.
    """
    a = grp.attrs
    other = a.get('other_store') or 'this store'
    lines = [f"{a.get('sweep')} ({a.get('resonators')}) matched to "
             f"vna{a.get('other_sweep')} of {other}"
             + (f" ({a.get('other_device')}, {a.get('other_cooldown')})"
                if a.get('other_store') else '')]
    if a.get('other_store') and open_other(dl.store_root(grp), grp)[0] \
            is None:
        lines.append('the other store could not be opened here: its fit '
                     'values are missing (only the matching is shown)')
    if summary['offset_hz'] is not None:
        lines.append(f"frequency offset of the other sweep in the matcher: "
                     f"{summary['offset_hz'] / 1e6:+.3f} MHz")
    c = summary['counts']
    lines.append(
        f"{summary['n_this']} resonances here, {summary['n_other']} in the "
        f"other sweep; {c.get(ONE_TO_ONE, 0)} matched one to one "
        f"({100 * summary['rate_this']:.1f}% of these, "
        f"{100 * summary['rate_other']:.1f}% of the other's)")
    rest = [f'{v} {k}' for k, v in sorted(c.items()) if k != ONE_TO_ONE]
    if rest:
        lines.append('other groups: ' + ', '.join(rest)
                     + ' (n:m = n resonances here matched to m there)')
    lines.append(f"{summary['n_ambiguous']} groups flagged ambiguous in "
                 'the matcher')
    d = summary['df_f']
    if d['n']:
        lines.append(f"fr change (fr - fr_other) / fr_other, {d['n']} "
                     f"pairs: median {d['median']:.4g}, 16-84% "
                     f"{d['p16']:.4g} to {d['p84']:.4g}")
    for q in ('Qi', 'Qc'):
        d, p = summary[f'{q}_ratio'], summary[f'{q}_pull']
        if d['n']:
            lines.append(
                f"{q} here / there, {d['n']} pairs valid in both: median "
                f"{d['median']:.3f}, 16-84% {d['p16']:.3f} to "
                f"{d['p84']:.3f}; "
                + (f"{100 * p['frac_3sigma']:.0f}% of {p['n']} changed by "
                   'more than 3 times the combined fit error'
                   if p['n'] else 'no fit errors'))
    return '\n'.join(lines)

def resonator_view(table):
    """
    Give each resonance of this sweep its match, for the resonator table
    and pages of the report.

    Parameters:
    table (pd.DataFrame): ``match_table`` output.

    Returns:
    view (pd.DataFrame): indexed by ``res_idx`` (this sweep's): ``match``,
        ``ambiguous``, ``matched_with`` (the other sweep's res_idx of the
        group, e.g. '111' or '170, 171'; blank if none), and both sweeps'
        ``fr_mhz``, ``Qi``, ``Qc`` (blank where not valid) with
        ``df_f``, ``Qi_ratio``, ``Qc_ratio`` (one-to-one only).
    """
    other = table[table['res_idx_other'] >= 0].groupby('group')[
        'res_idx_other'].apply(lambda v: ', '.join(str(int(x))
                                                    for x in sorted(v)))
    t = table[table['res_idx'] >= 0]
    out = pd.DataFrame(dict(
        res_idx = t['res_idx'].astype(int), match = t['match'],
        ambiguous = t['ambiguous'],
        matched_with = t['group'].map(other).fillna('')))
    for side in ('', '_other'):
        out['fr_mhz' + side] = (t['fr' + side] / 1e6).where(
            t['valid_fr' + side])
        for q in ('Qi', 'Qc'):
            out[q + side] = t[q + side].where(t[f'valid_{q}{side}'])
    for c in ('df_f', 'Qi_ratio', 'Qc_ratio'):
        out[c] = t[c]
    return out.set_index('res_idx', drop = False).sort_index()

def _ratio_panel(fig, gs, row, table, column, label, color = 'C0'):
    """
    Draw a ratio against resonant frequency (MHz) on a log axis, with
    the histogram of its log at the side and a line at 1. Ratios outside
    the plot limits (0.5th to 99.5th percentile, at least 0.8 to 1.25)
    are drawn at the limits as triangles of the same color, pointing
    the way they are off.

    Parameters:
    fig (Figure): the figure.
    gs (GridSpec): two columns, the second narrow.
    row (int): the row of the grid.
    table (pd.DataFrame): with ``fres`` and the column.
    column (str): the ratio.
    label (str): y label.
    color (str): color. Default 'C0'.

    Returns:
    ax (Axes): the scatter axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax = fig.add_subplot(gs[row, 0])
    hx = fig.add_subplot(gs[row, 1], sharey = ax)
    v = table[column].to_numpy(dtype = float)
    f = table['fres'].to_numpy(dtype = float) / 1e6
    ok = np.isfinite(v) & (v > 0)
    if ok.any():
        lo, hi = np.percentile(v[ok], [0.5, 99.5])
        lo, hi = min(lo, 0.8) / 1.05, max(hi, 1.25) * 1.05
        inside = ok & (v >= lo) & (v <= hi)
        ax.scatter(f[inside], v[inside], s = 12, color = color)
        n_out = int((ok & ~inside).sum())
        for sel, y, m in ((ok & (v > hi), hi, '^'), (ok & (v < lo), lo, 'v')):
            if sel.any():
                # the same color, a triangle pointing past the limit; one
                # legend entry for both sides
                ax.plot(f[sel], np.full(sel.sum(), y), m, color = color,
                        ms = 6, clip_on = False,
                        label = f'{n_out} outside plot limits' if n_out
                        else None)
                n_out = 0
        ax.set_yscale('log')
        ax.set_ylim(lo, hi)
        edges = np.linspace(np.log10(lo), np.log10(hi), 41)
        counts, _ = np.histogram(np.log10(v[inside]), edges)
        hx.barh(10. ** (0.5 * (edges[1:] + edges[:-1])), counts,
                height = np.diff(10. ** edges), color = color, alpha = 0.5)
        if (ok & ~inside).any():
            ax.legend(fontsize = 8, loc = 'upper right')
    ax.axhline(1., color = 'k', lw = 1., ls = '--', alpha = 0.7)
    fmt = FuncFormatter(lambda y, _: f'{y:.3g}')
    for axis in (ax.yaxis,):
        axis.set_major_locator(LogLocator(subs = (1., 2., 5.)))
        axis.set_major_formatter(fmt)
        axis.set_minor_formatter(FuncFormatter(lambda y, _: ''))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:,.10g}'))
    ax.set_ylabel(label)
    ax.grid(True, which = 'both', alpha = 0.3)
    hx.set_xlabel('pairs')
    plt.setp(hx.get_yticklabels(), visible = False)
    hx.grid(True, alpha = 0.3)
    return ax

def plot_match_changes(table, title = ''):
    """
    Plot the changes of the one-to-one pairs against frequency (MHz),
    each with a histogram at the side, and below them where the
    resonances that did not match one to one are.

    Rows: fr change ``df_f`` with its median; ``Qi_ratio`` and
    ``Qc_ratio`` with 1; the other groups as marks along the frequency
    axis (one line per kind).

    Parameters:
    table (pd.DataFrame): ``match_table`` output.
    title (str): figure title. Default ''.

    Returns:
    fig (Figure): the figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    rows = [('df_f', '(fr - fr_other) / fr_other', 'median'),
            ('Qi_ratio', 'Qi / Qi_other', 1.),
            ('Qc_ratio', 'Qc / Qc_other', 1.)]
    fig = plt.figure(figsize = (12, 2.8 * len(rows) + 1.8))
    gs = GridSpec(len(rows) + 1, 2, width_ratios = [4, 1], figure = fig,
                  wspace = 0.05, hspace = 0.35,
                  height_ratios = [1] * len(rows) + [0.55])
    one = table[table['match'] == ONE_TO_ONE].assign(bad = False)
    axes = []
    for k, (col, label, line) in enumerate(rows):
        if col == 'df_f':
            ax = treport._scatter_with_hist(fig, gs, k, one, col, label)
            v = one[col].to_numpy(dtype = float)
            if np.isfinite(v).any():
                ax.axhline(np.nanmedian(v), color = 'k', lw = 1., ls = '--',
                           alpha = 0.7, label = 'median')
                ax.legend(fontsize = 8, loc = 'upper right')
        else:
            ax = _ratio_panel(fig, gs, k, one, col, label + ' (log)',
                              color = f'C{k - 1}')
        ax.tick_params(labelbottom = False)
        axes.append(ax)
    axes[0].set_title(title)
    ax = fig.add_subplot(gs[len(rows), 0], sharex = axes[0])
    kinds = [m for m in sorted(table['match'].unique()) if m != ONE_TO_ONE]
    lines = kinds + ['ambiguous']
    for y, kind in enumerate(lines):
        sel = table['ambiguous'] if kind == 'ambiguous' \
            else table['match'] == kind
        f = table.loc[sel, 'fres'].to_numpy(dtype = float) / 1e6
        ax.plot(f, np.full(len(f), y), '|', ms = 12, mew = 1.5,
                color = f'C{(y + 3) % 10}')
    counts = [int(table['ambiguous'].sum()) if k == 'ambiguous'
              else int((table['match'] == k).sum()) for k in lines]
    ax.set_yticks(range(len(lines)))
    ax.set_yticklabels([f'{k} ({n})' for k, n in zip(lines, counts)],
                       fontsize = 8)
    ax.set_ylim(-0.7, len(lines) - 0.3)
    ax.set_title('Not matched one to one (resonances of both sweeps)',
                 fontsize = 9, loc = 'left')
    ax.grid(True, axis = 'x', alpha = 0.3)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:,.10g}'))
    ax.set_xlabel('Resonant frequency (MHz)')
    return fig

def plot_match_quality(table, title = ''):
    """
    Plot Qi and Qc of this sweep against the other's (log axes, with
    the 1:1 line), and the histograms of their changes in units of the
    combined fit error (with the unit normal distribution, which fit
    noise alone would give).

    Parameters:
    table (pd.DataFrame): ``match_table`` output.
    title (str): figure title. Default ''.

    Returns:
    fig (Figure): the figure.
    """
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize = (11, 9.5))
    one = table[table['match'] == ONE_TO_ONE]
    for j, q in enumerate(('Qi', 'Qc')):
        ok = one[f'valid_{q}'] & one[f'valid_{q}_other']
        x = one.loc[ok, f'{q}_other'].to_numpy(dtype = float)
        y = one.loc[ok, q].to_numpy(dtype = float)
        pos = (x > 0) & (y > 0)
        ax = axs[0, j]
        ax.scatter(x[pos], y[pos], s = 10, alpha = 0.6, color = f'C{j}')
        if pos.any():
            lo = min(x[pos].min(), y[pos].min()) / 1.3
            hi = max(x[pos].max(), y[pos].max()) * 1.3
            ax.plot([lo, hi], [lo, hi], 'k--', lw = 1., alpha = 0.7)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_aspect('equal')
        ax.set_xlabel(f'{q} of the other sweep')
        ax.set_ylabel(f'{q} of this sweep')
        ax.set_title(f'{q}: {int(pos.sum())} pairs valid in both')
        ax.grid(True, which = 'both', alpha = 0.3)
        ax = axs[1, j]
        p = np.abs(one[f'{q}_pull'].to_numpy(dtype = float))
        p = p[np.isfinite(p)]
        if len(p):
            from scipy.special import erf
            # |pull| on a log axis: fit noise alone (a unit normal pull)
            # puts most pairs below 1, and none far above 3
            edges = np.linspace(-2., 4., 49)
            x = np.log10(np.clip(p, 10. ** edges[0], 10. ** edges[-1]))
            ax.hist(x, edges, color = f'C{j}', alpha = 0.6,
                    label = f'{len(p)} pairs (outside plot limits: at '
                    'the limits)')
            cdf = erf(10. ** edges / np.sqrt(2.))
            ax.step(edges[:-1], len(p) * np.diff(cdf), where = 'post',
                    color = 'k', lw = 1., label = 'fit noise alone')
            ax.axvline(np.log10(3.), color = 'C3', ls = ':', lw = 1.,
                       label = f'3: {100 * np.mean(p > 3):.0f}% above')
            ax.legend(fontsize = 8)
            ax.set_xticks(range(-2, 5))
            ax.set_xticklabels([f'{10. ** e:g}' for e in range(-2, 5)])
        ax.set_xlabel(f'|{q} - {q}_other| / combined fit error')
        ax.set_ylabel('pairs')
        ax.grid(True, alpha = 0.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig

def export_match_report(root, grp, out_dir, prefix, dpi = 110,
                        table = None):
    """
    Write a match's figures and table.

    Parameters:
    root (zarr.Group): this store's root.
    grp (zarr.Group): the ``res_match{m}`` group.
    out_dir (str): the folder for the figures and the CSV.
    prefix (str): the file name prefix (e.g. '<device>_res_match0').
    dpi (int): figure resolution. Default 110.
    table (pd.DataFrame or None): ``match_table`` output, if made
        already. Default None: made here.

    Returns:
    paths (dict): ``changes``, ``quality`` (PNG), ``csv``.
    summary (dict): ``match_summary`` output.
    text (str): ``summary_text`` output.
    """
    import matplotlib.pyplot as plt
    if table is None:
        table = match_table(root, grp)
    summary = match_summary(table, grp)
    paths = dict(changes = os.path.join(out_dir, f'{prefix}_changes.png'),
                 quality = os.path.join(out_dir, f'{prefix}_quality.png'),
                 csv = os.path.join(out_dir, f'{prefix}.csv'))
    a = grp.attrs
    name = grp.basename
    there = f"{a.get('other_device') or ''} {a.get('other_cooldown') or ''}" \
        .strip() or 'the other sweep'
    fig = plot_match_changes(table, f'{name}: {a.get("sweep")} against '
                             f'{there}, {summary["counts"].get(ONE_TO_ONE, 0)}'
                             ' one-to-one pairs')
    fig.savefig(paths['changes'], dpi = dpi, bbox_inches = 'tight')
    plt.close(fig)
    fig = plot_match_quality(table, f'{name}: Qi and Qc against {there}')
    fig.savefig(paths['quality'], dpi = dpi, bbox_inches = 'tight')
    plt.close(fig)
    table.to_csv(paths['csv'], index = False)
    return paths, summary, summary_text(summary, grp)
