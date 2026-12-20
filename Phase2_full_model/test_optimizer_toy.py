"""Check optimizer.py with a fake cost whose best widths are known. No sim needed.
Run from the repo root:  python3 -m Phase2_full_model.test_optimizer_toy
Expected with vary_widths=True: line A wins at cost 1000.0, 6-filter widths about [0.0045, 0.0035, 0.0030], converged True."""
import numpy as np
from sim_package.optimizer import params_to_edges, start_widths, optimize_all

zbar, sigma_z = 0.2970, 0.00527                  # Bullet: mean redshift, and sigma_v / c * (1 + zbar)
target = {"A": np.array([0.0045, 0.0035, 0.0030]), "B": np.array([0.004, 0.004, 0.004])}

def toy_cost(edges_z, line):
    """Fake cost: lowest (1000) when the widths, centre outward, equal target[line]. Line B is 50 worse than line A."""
    w = np.diff(edges_z)[len(edges_z) // 2:]
    return 1000 + 1e9 * np.sum((w - target[line][:len(w)]) ** 2) + (50 if line == "B" else 0)

print("start edges, 6 filters:", np.round(params_to_edges(start_widths(6, sigma_z, 2.0), zbar), 5))
for vary in (False, True):
    print("vary_widths =", vary)
    for r in optimize_all(toy_cost, ["A", "B"], [4, 6], zbar, sigma_z, lambda line: 0.0012, vary_widths=vary):
        print(f"  line {r['line']}  n {r['n']}  cost {r['cost']:8.1f}  widths_z {np.round(r['widths_z'], 5)}  "
              f"converged {r['converged']}  passes {r['passes']}")