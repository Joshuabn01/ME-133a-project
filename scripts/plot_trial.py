"""Plot one recorded pseudoinverse trial with Matplotlib."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    """Read one CSV, save diagnostic and joint plots, and print the outcome."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial_csv', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('log/plots'))
    args = parser.parse_args()
    with args.trial_csv.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error('The CSV contains no samples')

    def column(name):
        return np.array([float(row[name]) for row in rows])

    scenario = rows[0]['scenario']
    time = column('simulation_time_s')
    if any(row['scenario'] != scenario for row in rows) or np.any(np.diff(time) <= 0):
        parser.error('Expected one scenario with strictly increasing simulation time')
    capture = next((float(row['capture_time_s']) for row in rows if row['capture_time_s']), None)
    joints = [name.removesuffix('_urdf_limit_rad_s') for name in rows[0]
              if name.endswith('_urdf_limit_rad_s')]
    velocities = np.array([column(f'{joint}_rad_s') for joint in joints])
    limits = np.array([float(rows[0][f'{joint}_urdf_limit_rad_s']) for joint in joints])
    peak_velocity = np.max(np.abs(velocities), axis=0)
    condition = column('condition_number')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def save(figure, axes, suffix):
        for axis in axes.flat:
            axis.set_xlabel('Simulated time (s)')
            axis.grid(alpha=0.25)
            if capture is not None:
                axis.axvline(capture, color='black', linestyle=':', label='Capture')
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize='small')
        figure.suptitle(f'{scenario} | Moore–Penrose pseudoinverse')
        path = args.output_dir / f'{args.trial_csv.stem}_{suffix}.png'
        figure.savefig(path, dpi=150)
        plt.close(figure)
        print(path)

    figure, axes = plt.subplots(3, 2, figsize=(11, 10), layout='constrained')
    series = [
        (column('sigma_min'), 'Minimum scaled singular value'),
        (np.where(np.isfinite(condition), condition, np.nan), 'Condition number'),
        (column('manipulability'), 'Scaled manipulability'),
        (peak_velocity, 'Peak absolute joint speed (rad/s)'),
        (column('position_error_m'), 'Position tracking error (m)'),
        (column('orientation_error_rad'), 'Orientation tracking error (rad)'),
    ]
    for axis, (values, label) in zip(axes.flat, series):
        axis.plot(time, values)
        axis.set_ylabel(label)
    axes[0, 1].set_yscale('log')
    if np.any(np.isinf(condition)):
        axes[0, 1].plot(time[np.isinf(condition)], np.full(np.sum(np.isinf(condition)), 0.95),
                        'r.', transform=axes[0, 1].get_xaxis_transform(), label='Infinite')
    for key, color in [('poor', 'tab:red'), ('warning', 'goldenrod')]:
        axes[0, 0].axhline(float(rows[0][f'conditioning_{key}_sigma']), color=color,
                          linestyle='--', label=key.title())
    if np.all(np.isfinite(limits)):
        axes[1, 1].axhline(max(limits), color='tab:red', linestyle='--', label='Largest URDF limit')
    save(figure, axes, 'diagnostics')

    figure, axes = plt.subplots(2, 1, figsize=(11, 8), layout='constrained')
    for joint, velocity in zip(joints, velocities):
        axes[0].plot(time, column(f'{joint}_rad'), label=joint.replace('_', ' '))
        axes[1].plot(time, velocity)
    for limit in np.unique(limits[np.isfinite(limits)]):
        axes[1].axhline(limit, color='tab:red', linestyle='--', label=f'URDF ±{limit:.4g} rad/s')
        axes[1].axhline(-limit, color='tab:red', linestyle='--')
    axes[0].set_ylabel('Joint position (rad)')
    axes[0].margins(x=0.02)
    axes[1].set_ylabel('Joint velocity (rad/s)')
    save(figure, axes, 'joints')

    outcome = rows[-1]['capture_status']
    print(f'{scenario}: {outcome}; capture time {capture if capture is not None else "none"} s; '
          f'min sigma {min(series[0][0]):.4g}; max condition {max(condition):.4g}; '
          f'peak joint speed {max(peak_velocity):.4g} rad/s')


if __name__ == '__main__':
    main()
