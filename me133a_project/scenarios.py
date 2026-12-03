"""Startup overrides for the repeatable Canadarm interception scenarios."""

DEFAULT_DEMO_PAUSE = 1.0  # Seconds to hold at home between independent trials.

# Each preset inherits the Phase 1 home joints, rod dimensions, world-Y spin,
# and translation profile. The rod derives its start from its intercept.
SCENARIOS = {
    'baseline': {},
    'nominal': {'rod_intercept_position': [8.0, 5.0, 5.0]},
    'far': {'rod_intercept_position': [3.0, 16.5, 1.0]},
    'near': {
        'rod_intercept_position': [2.0, 1.55, 0.7],
        'approach_direction': [0.0, -1.0, 0.0],
    },
    'lateral': {'rod_intercept_position': [7.0, 10.0, 2.0]},
    'unreachable': {'rod_intercept_position': [21.0, 3.0, 2.0]},
}
