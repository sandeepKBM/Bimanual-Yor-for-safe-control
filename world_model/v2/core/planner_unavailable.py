"""core/planner_unavailable.py -- the one exception of the pick reach query (teleop HUD) ("can I pick <object> from here?").  No physics, no imports."""


class PlannerUnavailable(Exception):
    """the pick planner cannot answer at all (module missing, robot has no NERO arms): the answer is UNKNOWN, never YES."""
