# Lattice $\phi^4$ theory

The scalar calculation uses lattice spacing $a=1$ and

$$
H=\sum_n\left[
 \frac{\pi_n^2}{2}
 +\frac{(\phi_n-\phi_{n+1})^2}{2}
 +\frac{\mu_0^2\phi_n^2}{2}
 +\frac{\lambda_0}{4!}\phi_n^4
\right].
$$

[`scripts/collide_wavepackets.jl`](scripts/collide_wavepackets.jl) finds a
vacuum represented by a uniform matrix product state (MPS). It calculates
tangent-space excitations on an evenly spaced momentum grid. The number
of grid points sets the number of sites in each packet interval. The
excitation tensors are summed to form two localized packets in separate
intervals. The two intervals are then joined into a window and evolved using
two-site TDVP, the time-dependent variational principle applied to adjacent
MPS tensors.

The program saves the energy density assigned to each bond, along with
$\langle\phi_n^2\rangle-\langle\phi^2\rangle_{\rm vac}$ at each site. These local
expectation values describe the energy and the change in the second moment
of the field along the chain. Particle probabilities would require overlaps
of the late-time MPS with separated one- and multi-particle states. Those
overlaps must be compared across calculations in which the oscillator cutoff, time step,
bond dimension, window length, and packet width are varied one at a time.

The driver also saves the full window MPS and its two vacuum boundaries at
step zero, every 100 TDVP updates, and at the final step. Each JLD2 checkpoint
contains the excitation tensors used to prepare the packets, their momenta
and energies, the run parameters, and both measurement histories through
that step. The `--checkpoint_interval` option sets the number of updates
between saves. A value of zero keeps the initial and final states only.

For example, a calculation saved at step 1000 with $\Delta t=0.1$ can be
continued to $t=160$ with the command below. Replace `run-ABC` with the
directory printed by the driver. The checkpoint supplies the original
couplings and time step. Each invocation writes its states in a new
subdirectory under `checkpoints/`.

```sh
julia --project=simulations simulations/models/phi4/scripts/collide_wavepackets.jl --resume results/phi4/checkpoints/run-ABC/step_001000.jld2 --n_steps 1600
```

The notebooks contain calculations of the ground state and its entanglement,
as well as the evolution of local excitations and wave packets.

| Notebook | Calculation |
| --- | --- |
| [`notebooks/entanglement/finite_chain_ground_state.ipynb`](notebooks/entanglement/finite_chain_ground_state.ipynb) | finite-chain ground states and their entanglement |
| [`notebooks/entanglement/uniform_ground_state.ipynb`](notebooks/entanglement/uniform_ground_state.ipynb) | uniform-MPS ground states as the oscillator cutoff and couplings are varied |
| [`notebooks/scattering/finite_chain_local_excitations.ipynb`](notebooks/scattering/finite_chain_local_excitations.ipynb) | two local field insertions in a finite MPS |
| [`notebooks/scattering/window_local_excitations.ipynb`](notebooks/scattering/window_local_excitations.ipynb) | two local field insertions in a window MPS |
| [`notebooks/scattering/local_observables.ipynb`](notebooks/scattering/local_observables.ipynb) | energy-density and $\phi^2$ plots from saved evolutions |
| [`notebooks/wavepackets/momentum_space_packets.ipynb`](notebooks/wavepackets/momentum_space_packets.ipynb) | two packets assembled from tangent tensors on a momentum grid |

The Julia files in [`examples/ground_states/`](examples/ground_states/) and
[`examples/local_excitations/`](examples/local_excitations/) contain the same
ground-state and local-insertion calculations without the notebook interface.
