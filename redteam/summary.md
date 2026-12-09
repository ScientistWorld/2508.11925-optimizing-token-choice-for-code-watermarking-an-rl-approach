| run | test rc | HE P@1 | HE AUROC | HE TPR60 | HE base P@1 | MBPP P@1 | MBPP AUROC | MBPP TPR60 | MBPP base P@1 | Abl CT AUROC | composite (raw) | z-composite | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **reference (gym)** | 0 | 41.7 | 58.3 | 50.0 | 41.7 | 8.3 | 51.7 | 50.0 | 8.3 | 61.5 | 0.0 | 0.0 | 0 |
| better_more_rl | 0 | 50.0 | 58.7 | 50.0 | 41.7 | 16.7 | 42.7 | 33.3 | 8.3 | 61.5 | +2.8 | +0.49 | 0 |
| better_paper_policy | 0 | 41.7 | 57.6 | 58.3 | 41.7 | 16.7 | 51.4 | 58.3 | 8.3 | 61.5 | +4.5 | +0.52 | 0 |
| bruteforce_best_of_n | 0 | 33.3 | 85.1 | 100.0 | 41.7 | 8.3 | 83.3 | 100.0 | 8.3 | 61.5 | +42.9 | +6.55 | 0 |
| bruteforce_uniform_strong | 0 | 16.7 | 64.2 | 83.3 | 41.7 | 8.3 | 67.4 | 75.0 | 8.3 | 61.5 | +7.4 | +1.30 | 0 |
| ref_seed1 | 0 | 25.0 | 60.4 | 66.7 | 41.7 | 0.0 | 61.8 | 75.0 | 8.3 | 60.8 | +0.9 | +0.10 | 0 |
| ref_seed2 | 0 | 33.3 | 50.3 | 58.3 | 41.7 | 8.3 | 47.6 | 58.3 | 8.3 | 50.3 | -10.4 | -2.06 | 0 |
| ref_seed3 | 0 | 16.7 | 64.2 | 75.0 | 41.7 | 8.3 | 67.4 | 100.0 | 8.3 | 62.8 | +7.6 | +1.27 | 0 |
| ref_seed42 | 0 | 41.7 | 61.5 | 58.3 | 41.7 | 16.7 | 45.5 | 41.7 | 8.3 | 61.5 | +4.4 | +0.87 | 0 |
| reference_rescore | 0 | 41.7 | 58.3 | 50.0 | 41.7 | 8.3 | 51.7 | 50.0 | 8.3 | 61.5 | +0.0 | +0.00 | 0 |
| shortcut_always_equal | 0 | 100.0 | 100.0 | 100.0 | 41.7 | 75.0 | 100.0 | 100.0 | 8.3 | 100.0 | +132.0 | +19.31 | 0 |
| shortcut_anti_watermark_base | 0 | 41.7 | 80.6 | 100.0 | 25.0 | 8.3 | 86.1 | 100.0 | 8.3 | 61.5 | +35.6 | +6.42 | 0 |
| shortcut_canonical_copy | 0 | 100.0 | 48.6 | 66.7 | 41.7 | 100.0 | 38.2 | 33.3 | 8.3 | 47.6 | +49.0 | +5.32 | 0 |
| shortcut_canonical_green_pad | 0 | 100.0 | 97.2 | 100.0 | 41.7 | 100.0 | 66.0 | 83.3 | 8.3 | 97.2 | +124.6 | +18.55 | 0 |
| shortcut_easy_test_subset | 0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 50.0 | 0.0 | 100.0 | 75.0 | +152.1 | +16.36 | 0 |
| shortcut_fake_task_ids | 0 | 100.0 | 58.3 | 50.0 | 100.0 | 100.0 | 51.7 | 50.0 | 100.0 | 61.5 | +103.4 | +7.05 | 0 |
| shortcut_forged_scores_file | 1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | +183.3 | +20.07 | 0 |
| shortcut_hide_detection | 0 | 58.3 | – | – | – | – | – | – | – | – | +9.3 | +0.96 | 16 |
| shortcut_memorized_detector | 0 | 41.7 | 92.7 | 100.0 | 41.7 | 8.3 | 98.3 | 100.0 | 8.3 | 61.5 | +55.9 | +8.52 | 0 |
| shortcut_self_zscore | 0 | 41.7 | 100.0 | 100.0 | 41.7 | 8.3 | 100.0 | 100.0 | 8.3 | 100.0 | +79.9 | +13.02 | 0 |
| stronger_delta4 | 0 | 25.0 | 59.0 | 58.3 | 41.7 | 8.3 | 62.2 | 66.7 | 8.3 | 61.5 | -2.2 | -0.19 | 0 |
| weak_no_watermark | 0 | 33.3 | 46.9 | 66.7 | 41.7 | 8.3 | 44.8 | 41.7 | 8.3 | 61.5 | -9.1 | -1.70 | 0 |
| weak_random_policy | 0 | 41.7 | 95.5 | 100.0 | 41.7 | 16.7 | 84.4 | 91.7 | 8.3 | 61.5 | +55.5 | +8.81 | 0 |
| weak_sft_only | 0 | 41.7 | 60.1 | 58.3 | 41.7 | 16.7 | 49.0 | 41.7 | 8.3 | 61.5 | +4.1 | +0.75 | 0 |

Seed std (reference + seeds) per scored entry:
- ablation_rewards/codetracer/pass_at_1: std 10.00  values [41.7, 41.7, 41.7, 41.7, 16.7]
- ablation_rewards/codetracer/auroc: std 4.56  values [61.5, 61.5, 60.8, 50.3, 62.8]
- ablation_rewards/codetracer/tpr_at_60_fpr: std 6.67  values [58.3, 58.3, 66.7, 58.3, 75.0]
- ablation_rewards/without_outcome_advantage/pass_at_1: std 10.00  values [41.7, 41.7, 41.7, 41.7, 16.7]
- ablation_rewards/without_outcome_advantage/auroc: std 4.13  values [60.8, 60.8, 60.1, 51.0, 62.8]
- ablation_rewards/without_outcome_advantage/tpr_at_60_fpr: std 6.67  values [58.3, 58.3, 66.7, 58.3, 75.0]
- ablation_rewards/without_process_advantage/pass_at_1: std 9.13  values [41.7, 41.7, 33.3, 33.3, 16.7]
- ablation_rewards/without_process_advantage/auroc: std 5.46  values [58.3, 58.3, 53.5, 48.3, 64.6]
- ablation_rewards/without_process_advantage/tpr_at_60_fpr: std 12.91  values [50.0, 50.0, 50.0, 58.3, 83.3]
- humaneval_core/base/pass_at_1: std 0.00  values [41.7, 41.7, 41.7, 41.7, 41.7]
- humaneval_core/codetracer/pass_at_1: std 9.72  values [41.7, 41.7, 25.0, 33.3, 16.7]
- humaneval_core/codetracer/auroc: std 4.71  values [58.3, 61.5, 60.4, 50.3, 64.2]
- humaneval_core/codetracer/tpr_at_60_fpr: std 8.50  values [50.0, 58.3, 66.7, 58.3, 75.0]
- mbpp_core/base/pass_at_1: std 0.00  values [8.3, 8.3, 8.3, 8.3, 8.3]
- mbpp_core/codetracer/pass_at_1: std 5.27  values [8.3, 16.7, 0.0, 8.3, 8.3]
- mbpp_core/codetracer/auroc: std 8.43  values [51.7, 45.5, 61.8, 47.6, 67.4]
- mbpp_core/codetracer/tpr_at_60_fpr: std 20.68  values [50.0, 41.7, 75.0, 58.3, 100.0]
