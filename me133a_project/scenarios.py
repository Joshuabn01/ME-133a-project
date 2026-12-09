"""Default interception points and approach sides in demonstration order."""

DEFAULT_DEMO_PAUSE = 1.0  # Playback seconds to hold between targets.
UNREACHABLE_REACH_TARGET = (15.0, 3.0, 1.0)

# Name, default intercept point (world metres), approach side (along the rod's local Y).
# The unreachable scenario uses its initial position instead of an intercept point.
# The unreachable scenario sets the rod's start position.
# UNREACHABLE_REACH_TARGET sets how far the arm extends toward the predicted rod.
DEMO_SCENARIOS = (
    ('nominal', (9.0, 4.0, 3.0), 1),
    ('lateral', (8.0, 8.0, 2.0), 1),
    ('near', (2.0, 1.55, 0.7), -1),
    ('far', (14.0, 3.0, 2.0), 1),
    ('unreachable', (19.0, 3.0, 2.0), 1),
    ('baseline', (9.0, 4.0, 3.5), 1),
)
