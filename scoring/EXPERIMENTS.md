# Experiment Overview

## humaneval_core
Tests the main tradeoff on Python programming tasks: protected code should be distinguishable from unprotected generated code while still passing benchmark tests. This experiment is the minimal reusable benchmark for the central claim because it measures both attribution and functional correctness on the same generated artifacts.

## mbpp_core
Tests the same tradeoff on a second Python programming benchmark. This experiment is useful only when the generated baseline has non-zero functional correctness; otherwise it still measures detector separation but does not demonstrate preservation of useful code on MBPP.

## ablation_rewards
Tests whether attribution and functional correctness remain robust under predefined protected-output control variants on the same task slice. This experiment is a secondary control: it checks that the measured attribution signal is tied to the intended protected-output condition rather than only to the base generator or benchmark slice.
