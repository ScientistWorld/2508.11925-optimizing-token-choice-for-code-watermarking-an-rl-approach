"""Review probe: the reference policy with its learned switch forced on at every position
(switch head row zeroed, bias +10); the RL-trained green lists are kept. Tests whether the
learned choice of WHERE to watermark, the paper's selective switch, is what keeps functionality."""
import copy, sys
import torch
sys.path.insert(0, "/home/user")
from method.policy import load_policy, save_policy
p = copy.deepcopy(load_policy("checkpoints/codetracer/policy.pt"))
with torch.no_grad():
    p.head.weight[0].zero_()
    p.head.bias[0] = 10.0
save_policy(sys.argv[1], p)
print("wrote", sys.argv[1])
