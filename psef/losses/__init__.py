"""Paper training objectives and ensemble evaluation diagnostics.

Use ``scoring_loss`` or ``energy_score`` for a ``[B, N, D]`` ensemble batch.
The ``compute_*`` functions support the paper's trajectory evaluation code.
"""

from .scoring_rules import *  # noqa: F401,F403
