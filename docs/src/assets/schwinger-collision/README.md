# Two-meson collisions in the bosonized Schwinger model

The [comparison figure (PDF)](meson_field_entropy_comparison.pdf) shows the total electric field and the von Neumann entropy during a collision at two vacuum angles, $\theta=\pi-\epsilon$. The incoming mesons have mean momenta $+0.6$ and $-0.6$ in lattice units. The panels use the observables of Fig. 3(a,b) of [Belyansky et al.](https://arxiv.org/pdf/2307.02522v2#page=4).

![Electric field, entanglement entropy and midpoint traces for both collisions](meson_field_entropy_comparison.png)

## Reproduce the figure

From the root of the companion repository, run the following with Python 3.11 or newer and NumPy and Matplotlib installed.

```sh
python docs/src/assets/schwinger-collision/plot_meson_collision.py --output-directory figures
```

The script reads the compressed field and entropy measurements directly. It writes `meson_field_entropy_comparison.pdf` and `meson_field_entropy_comparison.png`. The script uses the [book's figure style](../ising-collision/plot_overlaps.py). Add `--initial-profiles` to draw the two spatial profiles at $t=0$ separately. The files here reproduce the plots from measurements. The Julia time-evolution driver and the MPS checkpoints are outside this dataset.

## Recorded measurements

The [first run](epsilon0p04/) uses $\epsilon=0.04$ and the [second](epsilon0p07/) uses $\epsilon=0.07$. Each directory contains 242 measurements, from $t=0$ through $t=120$. Measurements were recorded every 0.5 time units, with one extra measurement at the restart step, $t=0.9$. The CSVs retain the original floating-point time values.

| File in each directory | Contents per measurement |
| --- | --- |
| `field.csv.gz` | $\langle\phi_n\rangle$, $E_T(n)/e=\beta\langle\phi_n\rangle/(2\pi)$ and the vacuum field on all 256 sites. The plot shows the total electric field. |
| `entropy.csv.gz` | Natural-log von Neumann entropy and bond dimension on 257 cuts, including the cuts at the boundaries with the infinite vacuum. |
| `bond_energy.csv.gz` | Excess and vacuum energies on all 255 bonds within the window. |
| `diagnostics.csv.gz` | Step, elapsed time, squared norm, internal excess energy, maximum bond dimension and edge energy. |

The simulations used a 256-site window, initial packet centers 64 and 192, $\sigma_p=0.06$, $\mu^2=0.1$, $\lambda=0.5$, and $\beta=\sqrt{4\pi}$. The onsite dimension was 12, the vacuum bond dimension was 8, and two-site TDVP used a maximum bond dimension of 24 and time step 0.1. The coordinates in the figure are relative to site 128. The entropy trace averages the two cuts adjacent to this site.

The two field traces reach minima of 0.02865 and 0.03795 at $t=88$ and $91$, respectively. The final squared norms are 0.8440 and 0.8495. The local observables include normalization by the state norm. The excess energy on internal bonds changes by $-1.30\%$ and $-1.18\%$. These finite-bond-dimension measurements illustrate screening during the first collision. Extracting particle-production probabilities would require additional channel measurements and convergence tests.

## Provenance

`input-settings.toml` and `run-settings.toml` record the requested and actual parameters. The runs used Julia 1.12.1, MPSKit 0.13.13 and TensorKit 0.17.1. Each directory also includes the vacuum and packet diagnostics in `packet-checks.toml`, the completion record, the start record and the restart step with its source-checkpoint SHA-256. [CSV-SHA256SUMS.txt](CSV-SHA256SUMS.txt) lists the SHA-256 of the original, uncompressed bytes for all eight CSVs. The published book figure was regenerated from these files using NumPy 2.4.6 and Matplotlib 3.10.9. The companion repository before this dataset was added is [a0cdb44](https://github.com/ujjwalbasumatary/qftonqc/tree/a0cdb442d9dc62157cfe9a823f977bcf1d569273).
