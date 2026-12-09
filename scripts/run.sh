#!/bin/bash
# TEMPORARY (red-team iteration): run the bundled red-team job.  Restored to
# the gym's original run.sh before the iteration ends.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
