"""Plot interception diagnostics or grounded dynamics from recorded CSV data."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial_csv', nargs='+', type=Path)
    parser.add_argument('--dynamics', action='store_true', help='Plot dynamics from one recorded run')
    parser.add_argument('--output-dir', type=Path, default=Path('log/plots'))
    args = parser.parse_args()
    if args.dynamics:
        try:
            plot_dynamics(args.trial_csv, args.output_dir)
        except ValueError as error:
            parser.error(str(error))
        return
    if len(args.trial_csv) != 1:
        parser.error('Provide one CSV for joint and tracking plots')
    args.trial_csv = args.trial_csv[0]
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


def plot_dynamics(paths, output_dir):
    """Plot a single trial or several chronological trials from the same demo."""
    trials = []
    for path in paths:
        with path.open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        if not rows or 'dynamics_event' not in rows[0]:
            raise ValueError(f'{path} contains no Phase 4 dynamics samples')
        trials.append(rows)

    def column(rows, key):
        return np.array([float(row[key]) if row[key] else np.nan for row in rows])

    def vector(rows, prefix, units):
        return np.column_stack([column(rows, f'{prefix}_{axis}_{units}') for axis in 'xyz'])

    trials.sort(key=lambda rows: float(rows[0]['global_time_s']))
    combined = [row for rows in trials for row in rows]
    if (len({row['run_id'] for row in combined}) != 1
            or np.any(np.diff(column(combined, 'global_time_s')) <= 0.)):
        raise ValueError('Select non-overlapping trial CSVs from the same simulation run')
    run_id = combined[0]['run_id']
    stem = f'{combined[0]["scenario"] if len(trials) == 1 else "demo"}_{run_id[:10]}_dynamics'
    output_dir.mkdir(parents=True, exist_ok=True)
    units_p, units_h = 'kg_m_s', 'kg_m2_s'
    events = [(float(row['global_time_s']), row['dynamics_event']) for row in combined
              if row['dynamics_event']]
    transitions = [(float(rows[0]['global_time_s']), rows[0]['scenario']) for rows in trials]
    event_styles = {'capture': ('tab:green', '--'), 'release': ('tab:red', ':')}

    def time_axis(ax, ylabel, data, labels=()):
        for index, rows in enumerate(trials):
            time = column(rows, 'global_time_s')
            values = data(rows).reshape(len(rows), -1)
            for i, series in enumerate(values.T):
                label = labels[i] if labels and index == 0 else None
                ax.plot(time, series, color=f'C{i % 10}',
                        linestyle='-' if i < 10 else '--', label=label)
        for tick, scenario in transitions[1:]:
            ax.axvline(tick, color='.5', linewidth=.8)
        seen = set()
        for tick, event in events:
            color, style = event_styles[event]
            ax.axvline(tick, color=color, linestyle=style, alpha=.55, linewidth=.9,
                       label=event.title() if event not in seen else None)
            seen.add(event)
        ax.set(xlabel='Global simulated time (s)', ylabel=ylabel)
        ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, ncols=3)

    def save(fig, suffix):
        path = output_dir / f'{stem}_{suffix}.png'
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(path)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    time_axis(axes[0, 0], 'System COM (m)', lambda r: vector(r, 'system_com', 'm'), 'XYZ')
    time_axis(axes[0, 1], 'Displacement (m)', lambda r: np.column_stack((
        column(r, 'com_displacement_m'), column(r, 'scenario_com_displacement_m'))),
        ('From initial COM', 'From trial start'))
    time_axis(axes[1, 0], 'Combined mass (kg)', lambda r: column(r, 'system_mass_kg'))
    for tick, name in transitions:
        axes[0, 0].annotate(name, (tick, .03), xycoords=axes[0, 0].get_xaxis_transform(),
                            rotation=90, fontsize=7)
    axes[1, 1].remove()
    ax = fig.add_subplot(2, 2, 4, projection='3d')
    for rows in trials:
        ax.plot(*vector(rows, 'system_com', 'm').T, label=rows[0]['scenario'])
        for event, (color, _) in event_styles.items():
            points = [row for row in rows if row['dynamics_event'] == event]
            if points:
                ax.scatter(*vector(points, 'system_com', 'm').T, color=color, s=14)
    ax.set(xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)', title='System COM trajectory')
    ax.legend(fontsize=7)
    save(fig, 'com')

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout='constrained')
    time_axis(axes[0, 0], 'Linear momentum (kg m/s)',
              lambda r: vector(r, 'system_linear_momentum', units_p), 'XYZ')
    time_axis(axes[0, 1], 'Linear momentum magnitude (kg m/s)',
              lambda r: column(r, 'system_linear_momentum_norm_kg_m_s'))
    time_axis(axes[1, 0], 'Angular momentum at COM (kg m²/s)',
              lambda r: vector(r, 'system_angular_momentum', units_h), 'XYZ')
    time_axis(axes[1, 1], 'Angular momentum magnitude (kg m²/s)',
              lambda r: column(r, 'system_angular_momentum_norm_kg_m2_s'))
    time_axis(axes[2, 0], 'Angular momentum magnitude (kg m²/s)', lambda r: np.column_stack([
        np.linalg.norm(vector(r, name, units_h), axis=1) for name in ('system_spin', 'system_orbital')
    ]), ('Intrinsic', 'Orbital'))
    time_axis(axes[2, 1], 'Minimum scaled singular value', lambda r: column(r, 'sigma_min'))
    save(fig, 'momentum')

    links = [key.removeprefix('link_').removesuffix('_spin_x_kg_m2_s')
             for key in combined[0] if key.startswith('link_') and key.endswith('_spin_x_kg_m2_s')]

    def link_contributions(rows):
        values = np.column_stack([
            np.linalg.norm(vector(rows, f'link_{name}_spin', units_h)
                           + vector(rows, f'link_{name}_orbital', units_h), axis=1) for name in links
        ])
        if 'rod' in links:
            values[[row['rod_in_system'] != 'True' for row in rows], links.index('rod')] = np.nan
        return values

    fig, ax = plt.subplots(figsize=(12, 5), layout='constrained')
    time_axis(ax, 'Link angular momentum at system COM (kg m²/s)', link_contributions, links)
    save(fig, 'links')

    summary = []
    for rows in trials:
        P = column(rows, 'system_linear_momentum_norm_kg_m_s')
        H = column(rows, 'system_angular_momentum_norm_kg_m2_s')
        rates = [key.removesuffix('_urdf_limit_rad_s') + '_rad_s' for key in rows[0]
                 if key.endswith('_urdf_limit_rad_s')]
        summary.append({
            'scenario': rows[0]['scenario'],
            'capture_success': any(row['dynamics_event'] == 'capture' for row in rows),
            'max_com_displacement_m': np.max(column(rows, 'com_displacement_m')),
            'peak_linear_momentum_kg_m_s': np.max(P),
            'peak_angular_momentum_kg_m2_s': np.max(H),
            'rms_angular_momentum_kg_m2_s': np.sqrt(np.mean(H**2)),
            'min_sigma': np.min(column(rows, 'sigma_min')),
            'max_condition_number': np.max(column(rows, 'condition_number')),
            'peak_joint_velocity_rad_s': np.max(np.abs([column(rows, key) for key in rates])),
        })
    path = output_dir / f'{stem}_summary.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(path)


if __name__ == '__main__':
    main()
