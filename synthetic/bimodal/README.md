# Bimodal bagged representations (paper App. I.4, Fig. 14)

`bimodal.py` fits one TSL stage with 389 bagged grid tensors on

$f(x_1, x_2) = \exp(\sin x_1 \cos x_2) + x_1$, $x_1, x_2 \sim U[-4, 4]$,
noise-free, $n = 5000$ (seed 0),

with `n_iter=20`, `split_try=10`, `alpha=1e-2`, `min_interval_samples=20`,
`tilt_tau=tilt_rho=0`, `similarity_threshold=0.1` (trimming parameter
$\xi = 0.9$), and plots the stage-1 backbones of the bagged grids. The fit is
deterministic, so the script needs no stored model.

| Paper | Command | Output |
|---|---|---|
| Fig. 14 | `python bimodal.py` | `figures/backbone_bimodal_epoch0.pdf` |
| $n_{\text{grids}} = 389$, $\lvert\mathcal{K}\rvert = \lceil (1-\xi)\, n_{\text{grids}} \rceil = 39$, legend thresholds $\lambda_+ + \lambda_- < 4.2$ / $\ge 8.4$ | `python bimodal.py` | printed; figure legend |

Runs in a few seconds (`RAYON_NUM_THREADS=4`).
