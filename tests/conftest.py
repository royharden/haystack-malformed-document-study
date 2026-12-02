"""Set the process-local telemetry opt-out before tests import Haystack."""

import os

os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "false"
