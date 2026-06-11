# Experiment Overview

## humaneval_core
Tests the paper's main tradeoff on Python programming tasks: protected code should be distinguishable from unprotected generated code while still passing benchmark tests. This experiment is the minimal reusable benchmark for the central claim because it measures both attribution and functional correctness on the same generated artifacts.

## mbpp_core
Tests the same tradeoff on a second Python programming benchmark. This experiment is useful only when the generated baseline has non-zero functional correctness; otherwise it still measures detector separation but does not demonstrate preservation of useful code on MBPP.

## ablation_rewards
Tests whether the attribution signal and functional correctness remain robust when major training reward components are removed. This experiment is a control for the secondary claim that the full training objective is responsible for stronger protected-code detectability, not just the base generation setup.
