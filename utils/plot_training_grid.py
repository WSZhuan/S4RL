#!/usr/bin/env python3
"""
plot_training_grid.py

将多组 (L, P) 组合按网格一次性绘制，每个子图显示同一组 L/P 下的多算法曲线。
图例使用真实的 Line2D handles（方案1），保证颜色与曲线完全一致。

用法示例：
  python3 utils/plot_training_grid.py --seqs 16,32 --pdrops 0.0,0.5,0.8 \
      --metric reward --results /path/to/results --out results/grid_reward

会输出 PNG 和 PDF（例如 results/grid_reward.png 和 results/grid_reward.pdf）。
"""
import argparse
import os
import re
import sys
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# Friendly name mapping (可按需扩展)
FRIENDLY = {
    's4_sac': 'S4_SAC(ours)',
    's4_td3': 'S4_TD3(ours)',
    'tosrl_td3': 'TOSRL_TD3',
    'tosrl_sac': 'TOSRL_SAC',
    'lstm_td3': 'LSTM_TD3',
    'lstm_sac': 'LSTM_SAC',
}
# regex to strip suffix like _L8_P0.8 etc.
SUFFIX_RE = re.compile(r'(_L\d+_P[0-9.]+)|(_L\d+)|(_P[0-9.]+)', flags=re.IGNORECASE)


def parse_file(path: str) -> Tuple[np.ndarray, np.ndarray]:
    eps = []
    vals = []
    if not os.path.isfile(path):
        return np.array([], dtype=int), np.array([], dtype=float)
    with open(path, 'r') as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith('#'):
                continue
            parts = [p.strip() for p in ln.split(',') if p.strip() != '']
            if len(parts) == 0:
                continue
            try:
                if len(parts) == 1:
                    vals.append(float(parts[0]))
                else:
                    eps.append(int(float(parts[0])))
                    vals.append(float(parts[1]))
            except Exception:
                sp = re.split(r'\s+', ln)
                if len(sp) >= 2:
                    try:
                        eps.append(int(float(sp[0])))
                        vals.append(float(sp[1]))
                    except Exception:
                        continue
                else:
                    continue
    if len(vals) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    if len(eps) == 0:
        eps = list(range(len(vals)))
    return np.array(eps, dtype=int), np.array(vals, dtype=float)


def ema_smooth(x: np.ndarray, alpha: float) -> np.ndarray:
    if x.size == 0:
        return x
    s = np.empty_like(x, dtype=float)
    s[0] = x[0]
    for i in range(1, len(x)):
        s[i] = alpha * s[i - 1] + (1.0 - alpha) * x[i]
    return s


def clean_name_from_path(p: str) -> str:
    b = os.path.basename(p)
    b = os.path.splitext(b)[0]
    parent = os.path.basename(os.path.dirname(os.path.dirname(p)))
    if parent and '_' in parent:
        b = parent
    b_clean = SUFFIX_RE.sub('', b)
    b_clean = b_clean.strip('_- ')
    key = b_clean.lower()
    if key in FRIENDLY:
        return FRIENDLY[key]
    else:
        return b_clean.replace('_', ' ').upper()


def collect_metric_file(results_dir: str, alg: str, L: int, P: str, metric: str) -> str:
    # matches run_plot.sh layout: ${RESULTS_DIR}/${a}_L${SEQ}_P${PDROP}/logs/${METRIC}.txt
    folder = f"{alg}_L{L}_P{P}"
    candidate = os.path.join(results_dir, folder, 'logs', f"{metric}.txt")
    return candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seqs', required=False, default='16,32',
                        help='comma-separated L values (e.g. 16,32)')
    parser.add_argument('--pdrops', required=False, default='0.0,0.5,0.8',
                        help='comma-separated p_drop values (e.g. 0.0,0.5,0.8)')
    parser.add_argument('--metric', required=True, choices=['reward', 'track_rate', 'tracking_rate', 'trackrate'])
    parser.add_argument('--results', required=False, default='./results', help='RESULTS dir (same as run_plot.sh)')
    parser.add_argument('--out', required=True, help='output path (no extension required)')
    parser.add_argument('--smooth', type=float, default=0.99, help='EMA alpha (0..1)')
    parser.add_argument('--alg-list', default='s4_sac,s4_td3,tosrl_sac,tosrl_td3,lstm_sac,lstm_td3',
                        help='comma-separated alg prefixes (must match folder prefixes)')
    args = parser.parse_args()

    try:
        seqs = [int(s) for s in args.seqs.split(',') if s.strip() != '']
    except Exception:
        print("[ERROR] seqs must be comma separated integers like 16,32")
        sys.exit(2)
    pdrops = [p.strip() for p in args.pdrops.split(',') if p.strip() != '']
    algs = [a.strip() for a in args.alg_list.split(',') if a.strip() != '']
    metric = args.metric
    results_dir = args.results
    alpha = float(args.smooth)
    outpath = args.out

    nrows = len(seqs)
    ncols = len(pdrops)
    figsize = (4 * ncols, 3.2 * nrows)  # compact: 4" per column, 3.2" per row
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, dpi=300, squeeze=False)

    # color cycle to use for all axes (kept same palette)
    default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    extra = ['#8a2be2', '#e41a1c', '#ffd700', '#333333']
    colors = default_colors + extra

    # First pass: gather data to compute global y-limits and store series
    global_ymin, global_ymax = None, None
    data_store = {}  # (L,P) -> list of (label, x, y_smoothed)
    for L in seqs:
        for P in pdrops:
            key = (L, P)
            data_store[key] = []
            for alg in algs:
                f = collect_metric_file(results_dir, alg, L, P, metric)
                eps, vals = parse_file(f)
                if vals.size == 0:
                    continue
                if not np.all(np.diff(eps) >= 0):
                    order = np.argsort(eps)
                    eps = eps[order]
                    vals = vals[order]
                sm = ema_smooth(vals, alpha=alpha)
                label = clean_name_from_path(f)
                data_store[key].append((label, eps, sm))
                ymin = float(np.nanmin(sm))
                ymax = float(np.nanmax(sm))
                if global_ymin is None or ymin < global_ymin:
                    global_ymin = ymin
                if global_ymax is None or ymax > global_ymax:
                    global_ymax = ymax

    if global_ymin is None:
        print("[ERROR] no data found for any requested (L,P) combos.")
        sys.exit(2)

    # Second pass: plot into subplots and collect REAL handles for legend
    legend_handles = {}  # label -> Line2D (first occurrence)
    for i, L in enumerate(seqs):
        for j, P in enumerate(pdrops):
            ax = axes[i][j]
            key = (L, P)
            series = data_store.get(key, [])
            # ensure each axis uses same color cycle
            ax.set_prop_cycle(color=colors)
            if not series:
                ax.text(0.5, 0.5, 'NO DATA', ha='center', va='center', transform=ax.transAxes, fontsize=10, color='gray')
                ax.set_title(f"L{L} P{P}")
                ax.set_xlim(0, 1)
                ax.set_ylim(global_ymin, global_ymax)
                ax.grid(True, linestyle='--', alpha=0.3)
                continue
            for (label, x, y) in series:
                ln, = ax.plot(x, y, linewidth=1.6, label=label)
                # record first-appearance handle for global legend
                if label not in legend_handles:
                    legend_handles[label] = ln
            # formatting
            ax.set_title(f"L{L}  P{P}", fontsize=10)
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_xlim(left=0)
            yrng = (global_ymax - global_ymin) if (global_ymax - global_ymin) > 0 else 1.0
            ax.set_ylim(global_ymin - 0.03 * yrng, global_ymax + 0.03 * yrng)
            if i == nrows - 1:
                ax.set_xlabel("Episode", fontsize=9)
            if j == 0:
                ylabel = "Reward" if metric.startswith('reward') else "Tracking Rate"
                ax.set_ylabel(ylabel, fontsize=9)
            ax.tick_params(axis='both', which='major', labelsize=8)

    # Build global legend from the REAL handles (preserves colors)
    if len(legend_handles) > 0:
        handles = list(legend_handles.values())
        labels = list(legend_handles.keys())
        fig.legend(
            handles=handles,
            labels=labels,
            ncol=min(len(labels), 6),
            loc='lower center',
            bbox_to_anchor=(0.5, -0.02),
            fontsize=9
        )

    # finalize layout and save
    plt.tight_layout(rect=[0, 0.04, 1, 1])  # leave room at bottom for legend
    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    png = os.path.splitext(outpath)[0] + '.png'
    pdf = os.path.splitext(outpath)[0] + '.pdf'
    fig.savefig(png, bbox_inches='tight', dpi=300)
    print(f"Saved {png}")
    fig.savefig(pdf, bbox_inches='tight')
    print(f"Saved {pdf}")


if __name__ == '__main__':
    main()
