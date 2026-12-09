#!/bin/bash
# Hardening job: full pipeline (gym base outputs, paper-scale CodeTracer training,
# baselines/variants/shortcuts through the dev and hidden-test evaluators, solo reference run).
set -uo pipefail
cd /home/user
time bash redteam/hardening/full_run.sh
