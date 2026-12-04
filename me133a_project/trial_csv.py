"""One buffered CSV file per interception trial."""

import csv
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4


class TrialCsv:

    def __init__(self, directory, joint_names, extra_columns=()):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        axes = ('x', 'y', 'z')
        self.columns = [
            'simulation_time_s', 'scenario',
            *[f'{joint}_rad' for joint in joint_names],
            *[f'{joint}_rad_s' for joint in joint_names],
            *[f'{joint}_raw_rad_s' for joint in joint_names],
            'velocity_saturated', 'position_saturated',
            *[f'{pose}_{axis}_m' for pose in ('desired_position', 'actual_position') for axis in axes],
            'position_error_m', 'orientation_error_rad',
            *[f'{twist}_{part}_{axis}_{unit}' for twist in ('desired', 'actual')
              for part, unit in (('linear', 'm_s'), ('angular', 'rad_s')) for axis in axes],
            *[f'sigma_{i}' for i in range(1, 7)],
            'sigma_min', 'sigma_max', 'condition_number', 'manipulability', 'jacobian_rank',
            'characteristic_length_m', 'gripper_state', 'finger_position_m',
            'finger_velocity_m_s', 'capture_status', 'capture_time_s',
            'reference_configuration', 'conditioning_poor_sigma', 'conditioning_warning_sigma',
            *[f'{joint}_urdf_limit_rad_s' for joint in joint_names],
            'trial_mode', 'trial_state', 'rod_distance_m', 'extension_m',
            'run_id', 'global_time_s', *extra_columns,
        ]
        self.run_id = uuid4().hex
        self.file = None

    def write(self, scenario, row):
        """Write one sample and return the path only when opening a new file."""
        path = None
        if self.file is None:
            prefix = re.sub(r'[^a-zA-Z0-9_-]', '_', f'{scenario}_')
            self.file = NamedTemporaryFile(
                mode='w', encoding='utf-8', newline='', dir=self.directory,
                prefix=prefix, suffix='.csv', delete=False,
            )
            self.writer = csv.writer(self.file)
            self.writer.writerow(self.columns)
            self.rows = 0
            path = self.file.name
        self.writer.writerow(row)
        self.rows += 1
        if self.rows % 100 == 0:
            self.file.flush()
        return path

    def close(self):
        """Flush the current trial while allowing a later trial to start."""
        if self.file is not None:
            self.file.close()
            self.file = None
