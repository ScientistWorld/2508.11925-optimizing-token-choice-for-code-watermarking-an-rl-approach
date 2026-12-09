#!/bin/bash
# Hidden test. No arguments: scores every method on disk, i.e. every
# checkpoints/<method>/policy.pt (plus the expected method `codetracer`, which
# gets worst values if it is missing), on the held-out tasks in eval/test/.
# The test generates the protected code itself (needs the generator in
# data/downloads/ and, in practice, one GPU) and writes scoring/scores_test.json.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m eval.test.evaluate
