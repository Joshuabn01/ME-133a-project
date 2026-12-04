"""Targets in demonstration order, with the direction of the final approach along Y."""

DEFAULT_DEMO_PAUSE = 1.0  # Playback seconds to hold between targets.
UNREACHABLE_REACH_TARGET = (16.85, 3.0, 2.0)

# Name, rod intercept position (world metres), approach direction (+Y or -Y).
DEMO_SCENARIOS = (
    ('nominal', (8.0, 5.0, 5.0), 1),
    ('lateral', (7.0, 10.0, 2.0), 1),
    ('near', (2.0, 1.55, 0.7), -1),
    ('far', (3.0, 16.5, 1.0), 1),
    ('unreachable', (21.0, 3.0, 2.0), 1),
    ('baseline', (12.0, 3.0, 2.0), 1),
)
