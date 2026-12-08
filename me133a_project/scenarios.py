"""Targets in demonstration order, with the direction of the final approach along Y."""

DEFAULT_DEMO_PAUSE = 1.0  # Playback seconds to hold between targets.
UNREACHABLE_REACH_TARGET = (15.0, 3.0, 1.0)

# Name, rod intercept position (world metres), approach direction (+Y or -Y).
DEMO_SCENARIOS = (
    ('nominal', (9.0, 4.0, 3.0), 1),
    ('lateral', (8.0, 8.0, 2.0), 1),
    ('near', (2.0, 1.55, 0.7), -1),
    ('far', (14.0, 3.0, 2.0), 1),
    ('unreachable', (19.0, 3.0, 2.0), 1),
    ('baseline', (11.0, 2.0, 3.0), 1),
)
