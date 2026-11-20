# Scalar phi^4 collision in lattice units a = hbar = 1:
# H = Σₙ [piₙ²/2 + mu0_sq*phiₙ²/2 + lambda0*phiₙ⁴/24
#         + (phiₙ-phiₙ₊₁)²/2]. Keep d oscillator states per site.
# VUMPS prepares the uniform vacuum; tangent-space excitations B(p) are
# Fourier-summed with exp(-(p-p0)^2/(2σ_p^2)) at grid points nearest ±momentum.
# Two disjoint packet supports form a WindowMPS with vacuum boundaries.
# TDVP2 advances it for n_steps steps. Measure excess bond energy and <phi²>.

using MPSKit, TensorKit, Plots, LaTeXStrings, LinearAlgebra, JLD2, ArgParse
using QFTSimulations: commensurate_momentum_grid, two_particle_packet_tensors
# Dense onsite diagonalization and tensor contractions share one BLAS thread.
BLAS.set_num_threads(1)

"""
    DEFAULT_OUTPUT_DIRECTORY

Default output is `results/phi4/`, with `plots/` and `data/` subdirectories.
"""
const DEFAULT_OUTPUT_DIRECTORY = normpath(
    joinpath(@__DIR__, "..", "..", "..", "..", "results", "phi4")
)

"""
    parse_cmdline(arguments=ARGS)

Read the lattice couplings, oscillator dimension, MPS bond dimensions, and
packet setup. `sigma_p` is the momentum-amplitude width and `delta_p` the
requested grid spacing. `n_steps` counts updates of duration `dt`;
`evolution_bond_dimension = 0` selects twice the vacuum bond dimension.
"""
function parse_cmdline(arguments=ARGS; defaults=Dict())
    s = ArgParseSettings()

    @add_arg_table! s begin
        "--delta_p", "-p"
        help = "Momentum spacing"
        arg_type = Float64
        default = get(defaults, "delta_p", 0.1)
        "--local_dim", "-d"
        help = "Local Hilbert space dimension"
        arg_type = Int
        default = get(defaults, "local_dim", 5)
        "--bond_dimension", "-D"
        help = "Ground-state bond dimension"
        arg_type = Int
        default = get(defaults, "bond_dimension", 10)
        "--evolution_bond_dimension"
        help = "Maximum bond dimension during two-site TDVP (0 uses 2D)"
        arg_type = Int
        default = get(defaults, "evolution_bond_dimension", 0)
        "--lambda", "-l"
        help = "Bare lattice coupling lambda"
        arg_type = Float64
        default = get(defaults, "lambda", 2.0)
        "--mu_sq", "-m"
        help = "Bare lattice coupling squared"
        arg_type = Float64
        default = get(defaults, "mu_sq", 0.5)
        "--n_steps"
        help = "Number of completed time steps (the initial sample is extra)"
        arg_type = Int
        default = get(defaults, "n_steps", 799)
        "--dt"
        help = "Step size for time evolution"
        arg_type = Float64
        default = get(defaults, "dt", 0.1)
        "--sigma_p"
        help = "Gaussian amplitude standard deviation in momentum"
        arg_type = Float64
        default = get(defaults, "sigma_p", 0.1 / sqrt(2))
        "--output_dir", "-o"
        help = "Root directory in which plots/ and data/ are created"
        arg_type = String
        default = get(defaults, "output_dir", DEFAULT_OUTPUT_DIRECTORY)
        "--momentum", "-k"
        help = "Momentum about which the wavepackets are centered"
        arg_type = Float64
        default = get(defaults, "momentum", 0.3)
        "--checkpoint_interval"
        help = "Save the full MPS every N updates, plus the initial and final states (0 saves endpoints only)"
        arg_type = Int
        default = get(defaults, "checkpoint_interval", 100)
        "--resume"
        help = "Continue from a phi^4 state checkpoint; --n_steps is the total target step"
        arg_type = String
    end

    return parse_args(arguments, s)
end

"""
    matrix_elems(d)

Return `(phi, phi2, pi2, phi4)` as `TensorMap`s in `d` oscillator states,
with `phi = (a + a†)/√2`. Powers are formed before projection, retaining
contributions from intermediate states above the cutoff.
"""
function matrix_elems(d)
    phi_sq = zeros(ComplexF64, (d, d))
    pi_sq = zeros(ComplexF64, (d, d))
    phi_4 = zeros(ComplexF64, (d, d))
    phi = zeros(ComplexF64, (d, d))
    for i in 2:d
        phi[i, i-1] = sqrt((i - 1) / 2)
        phi[i-1, i] = sqrt((i - 1) / 2)
    end
    for i in 1:d
        if i < d - 1
            phi_sq[i, i+2] = sqrt(i * (i + 1)) / 2
            phi_sq[i+2, i] = sqrt(i * (i + 1)) / 2
            pi_sq[i, i+2] = -sqrt(i * (i + 1)) / 2
            pi_sq[i+2, i] = -sqrt(i * (i + 1)) / 2
        end
        phi_sq[i, i] = (2 * i - 1) / 2
        pi_sq[i, i] = (2 * i - 1) / 2
    end
    for i in 1:d
        n = i - 1  # occupation number

        # diagonal
        phi_4[i, i] = (6 * n^2 + 6 * n + 3) / 4

        # connect |n> <-> |n+2>
        if i + 2 <= d
            val = (4 * n + 6) * sqrt((n + 1) * (n + 2)) / 4
            j = i + 2
            phi_4[i, j] = val
            phi_4[j, i] = val   # Hermitian
        end

        # connect |n> <-> |n+4>
        if i + 4 <= d
            val = sqrt((n + 1) * (n + 2) * (n + 3) * (n + 4)) / 4
            j = i + 4
            phi_4[i, j] = val
            phi_4[j, i] = val   # Hermitian
        end
    end
    ϕ2 = TensorMap(phi_sq, ℂ^d ← ℂ^d)
    π2 = TensorMap(pi_sq, ℂ^d ← ℂ^d)
    ϕ4 = TensorMap(phi_4, ℂ^d ← ℂ^d)
    ϕ = TensorMap(phi, ℂ^d ← ℂ^d)
    return ϕ, ϕ2, π2, ϕ4
end

"""
    get_ham(d, mu0_sq, lambda0)

Return the one-site-periodic infinite MPO for

    H = sum_n [pi_n^2/2 + mu0_sq phi_n^2/2 + lambda0 phi_n^4/24
               + (phi_n - phi_(n+1))^2/2].

The MPO writes the local density as

    h_(n,n+1) = pi_n^2/2 + mu0_sq phi_n^2/2
                + lambda0 phi_n^4/24 + phi_n^2 - phi_n phi_(n+1).

Thus the full `phi_n^2` part of the gradient term is assigned to the left end
of each bond. The local Hilbert space is the `d`-state oscillator space from
`matrix_elems`.
"""
function get_ham(d, μ0_sq, λ0)
    ϕ, ϕ2, π2, ϕ4 = matrix_elems(d)
    chain = PeriodicVector([ℂ^d])
    single_site_term = (μ0_sq * ϕ2 + π2) / 2 + λ0 * ϕ4 / 24 + ϕ2
    two_site_term = -ϕ ⊗ ϕ
    ham = InfiniteMPOHamiltonian(chain, 1 => single_site_term, (1, 2) => two_site_term)
    return ham
end

"""
    prep_gs(d, D, ham)

Return a one-site uniform ground-state MPS with physical dimension `d`
and bond dimension `D`, optimized by VUMPS at tolerance `1e-12`.
"""
function prep_gs(d, D, ham)
    ψ0 = InfiniteMPS(ℂ^d, ℂ^D)
    ψ, _, _ = find_groundstate(ψ0, ham, VUMPS(; tol=1e-12))
    return ψ
end

"""
    get_QPstate(psi_gs, ham, momenta)

Return `(energies, states)` from MPSKit's quasiparticle ansatz above the
uniform vacuum, in the supplied momentum order.
"""
function get_QPstate(ψ_gs, ham, momenta)
    energies, states = excitations(ham, QuasiparticleAnsatz(), momenta, ψ_gs)
    return energies, states
end

"""
    get_B_tensor_list(states)

Return dense excitation tensors in `(left bond, physical index, right bond)`
order. At each momentum, fix the phase by making component `[1,1,1]` real
and nonnegative.
"""
function get_B_tensor_list(states)
    n = length(states)
    B_list = Vector{Array{ComplexF64,3}}(undef, n)

    for i in 1:n
        VLs = states[i].VLs[1]
        Xs = states[i].Xs[1]

        B_tensor = VLs * Xs
        B_array = convert(Array, B_tensor)

        # take the window / chosen sector
        B_array_new = B_array[:, :, 1, :]   # 3D array now

        θ = angle(B_array_new[1, 1, 1])
        B_array_new .*= exp(-im * θ)
        B_list[i] = B_array_new
    end

    return B_list
end

"""
    create_B_packet(B_tensor_list, n, offset, mom_idx, delta_p, σ_p)

Fourier-sum the site tensor

    B(n) = Σ_i exp(-δp_i²/(2σ_p²)) exp(ip_i(n-offset)) B(p_i).

The tensors follow the grid `p_i = -π + (i-1)Δp` with `NΔp = 2π`.
`mom_idx` selects the central momentum and `δp_i` is its shortest wrapped
displacement. The complete two-packet window is normalized in `main`.
"""
function create_B_packet(B_tensor_list, n, offset, mom_idx, Δp, σ_p)
    p_max = length(B_tensor_list)
    shape_tensor = size(B_tensor_list[1])
    B_packet = zeros(ComplexF64, shape_tensor)
    for i in 1:p_max
        δp = mod((i - mom_idx) * Δp + π, 2π) - π
        p = -π + (i - 1) * Δp
        B_packet += exp(-δp^2 / (2σ_p^2)) * exp(im * p * (n - offset)) * B_tensor_list[i]
    end
    return B_packet
end

"""
    nearest_momentum_index(momentum, delta_p, n_momenta)

Return the one-based index nearest `momentum` on the grid starting at `-π`,
with spacing `2π/n_momenta`. Indices wrap across the Brillouin-zone boundary.
"""
function nearest_momentum_index(momentum, Δp, n_momenta)
    wrapped_momentum = mod(momentum + π, 2π) - π
    return mod(round(Int, (wrapped_momentum + π) / Δp), n_momenta) + 1
end

"""
    create_stacked_tensor(psi_gs, left_packet, right_packet, L)

Join two `L`-site supports, each with one excitation insertion, through
the inverse vacuum centre matrix `C⁻¹`. Return `2L` site `TensorMap`s;
outer and joining bonds have dimension `D` and packet interior bonds `2D`.
"""
function create_stacked_tensor(ψ_gs, B_packet_list_left, B_packet_list_right, L)
    AL = ψ_gs.AL[]
    AR = ψ_gs.AR[]
    AL_array = convert(Array, AL)
    AR_array = convert(Array, AR)
    D, d, _ = size(AL_array)

    length(B_packet_list_left) == L == length(B_packet_list_right) ||
        throw(DimensionMismatch("both packet supports must have length L"))

    C = ψ_gs.C[]
    Cinv = convert(Array, C \ id(domain(C)))
    dense_window = two_particle_packet_tensors(
        AL_array, AR_array, Cinv, B_packet_list_left, B_packet_list_right
    )
    return [
        TensorMap(mat, ℂ^(size(mat, 1)) ⊗ ℂ^d ← ℂ^(size(mat, 3)))
        for mat in dense_window
    ]
end

"Prepare the incoming two-particle state and retain the excitation basis in its original gauge."
function prepare_collision(parsed_args, ham, momenta)
    d, D = parsed_args["local_dim"], parsed_args["bond_dimension"]
    σ_p, momentum = parsed_args["sigma_p"], parsed_args["momentum"]
    Δp = step(momenta)
    L_sites = length(momenta)
    ψ_gs = prep_gs(d, D, ham)
    energies, states = get_QPstate(ψ_gs, ham, momenta)
    offset = L_sites ÷ 2
    mom_idx_left = nearest_momentum_index(momentum, Δp, L_sites)
    mom_idx_right = nearest_momentum_index(-momentum, Δp, L_sites)
    B_tensor_list = get_B_tensor_list(states)
    B_packet_list_left = [create_B_packet(B_tensor_list, n, offset, mom_idx_left, Δp, σ_p) for n in 1:L_sites]
    B_packet_list_right = [create_B_packet(B_tensor_list, n, offset, mom_idx_right, Δp, σ_p) for n in 1:L_sites]
    wavepacket_window = create_stacked_tensor(ψ_gs, B_packet_list_left, B_packet_list_right, L_sites)
    ψ_window = WindowMPS(ψ_gs, wavepacket_window)
    normalize!(ψ_window)
    reference = (; momenta=collect(momenta), energies, excitation_tensors=B_tensor_list)
    return ψ_window, reference
end

"Publish one self-contained checkpoint after the complete state and measurement history have been written."
function save_collision_checkpoint(directory, state, step, parameters, reference, energy_exp, phi_sq_exp)
    path = joinpath(directory, "step_$(lpad(string(step), 6, '0')).jld2")
    temporary, io = mktemp(directory)
    close(io)
    try
        jldopen(temporary, "w") do file
            file["format"] = "phi4-collision-v1"
            file["state"] = state
            file["step"] = step
            file["time"] = step * parameters["dt"]
            file["parameters"] = parameters
            file["reference"] = reference
            file["energy_exp"] = energy_exp[1:step+1, :]
            file["phi_sq_exp"] = phi_sq_exp[1:step+1, :]
            file["versions"] = (; julia=string(VERSION), mpskit=string(pkgversion(MPSKit)),
                tensorkit=string(pkgversion(TensorKit)), jld2=string(pkgversion(JLD2)))
        end
        mv(temporary, path)
    finally
        isfile(temporary) && rm(temporary)
    end
    println("Saved state at step $step to $path")
    flush(stdout)
    return path
end

"""
    main(arguments=ARGS)

Evolve a two-particle window with two-site TDVP, or continue a saved window
with `--resume FILE`. Each checkpoint contains the full MPS, its infinite
boundaries, the preparation basis, and both measurement histories through
the saved step. `--n_steps` is the absolute target on the original time axis.
"""
function main(arguments=ARGS)
    parsed_args = parse_cmdline(arguments)
    resume = parsed_args["resume"]
    saved = if !isnothing(resume)
        jldopen(resume, "r") do file
            get(file, "format", "") == "phi4-collision-v1" ||
                throw(ArgumentError("Expected a phi^4 state checkpoint in $resume"))
            Dict(key => file[key] for key in ("state", "step", "parameters", "reference", "energy_exp", "phi_sq_exp"))
        end
    end
    if !isnothing(saved)
        original = saved["parameters"]
        parsed_args = parse_cmdline(arguments; defaults=original)
        for (key, value) in original
            key in ("resume", "checkpoint_interval", "output_dir", "n_steps") && continue
            parsed_args[key] == value || throw(ArgumentError("Cannot change $key when resuming from step $(saved["step"])"))
        end
    end
    parsed_args["output_dir"] = abspath(parsed_args["output_dir"])
    start_step = isnothing(saved) ? 0 : saved["step"]
    n_steps, dt = parsed_args["n_steps"], parsed_args["dt"]
    n_steps >= start_step || throw(ArgumentError("n_steps must be at least $start_step"))
    interval = parsed_args["checkpoint_interval"]
    interval >= 0 || throw(ArgumentError("checkpoint_interval must be nonnegative"))
    D = parsed_args["bond_dimension"]
    D_arg = parsed_args["evolution_bond_dimension"]
    D_evolution = iszero(D_arg) ? 2D : D_arg
    D_evolution >= 2D || throw(ArgumentError("evolution_bond_dimension must be at least $(2D)"))
    d, μ0_sq, λ0 = parsed_args["local_dim"], parsed_args["mu_sq"], parsed_args["lambda"]
    n_momenta = round(Int, 2π / parsed_args["delta_p"])
    n_momenta >= 2 || throw(ArgumentError("delta_p must produce at least two momentum points"))
    momenta = commensurate_momentum_grid(n_momenta)
    println("Collision parameters: $parsed_args")
    # Each invocation owns a new directory, including branches resumed from the same state.
    parent = mkpath(joinpath(parsed_args["output_dir"], "checkpoints"))
    directory = mktempdir(parent; prefix="run-", cleanup=false)
    println("State checkpoints: $directory")
    ham = get_ham(d, μ0_sq, λ0)
    ψ_window, reference = isnothing(saved) ? prepare_collision(parsed_args, ham, momenta) :
        (saved["state"], saved["reference"])
    L = length(ψ_window)
    ψ_gs = ψ_window.left_gs
    Iden = TensorMap(Matrix{ComplexF64}(I, d, d), ℂ^d ← ℂ^d)
    ϕ, ϕ2, π2, ϕ4 = matrix_elems(d)
    ham_density = ((μ0_sq * ϕ2 + π2) / 2 + λ0 * ϕ4 / 24 + ϕ2) ⊗ Iden - ϕ ⊗ ϕ
    gs_value_energy = [real(expectation_value(ψ_gs, (i, i + 1) => ham_density)) for i in 1:L-1]
    gs_value_phi_sq = [real(expectation_value(ψ_gs, i => ϕ2)) for i in 1:L]
    energy_exp = zeros(Float64, n_steps + 1, L)
    phi_sq_exp = zeros(Float64, n_steps + 1, L)
    if !isnothing(saved)
        energy_exp[1:start_step+1, :] = saved["energy_exp"]
        phi_sq_exp[1:start_step+1, :] = saved["phi_sq_exp"]
    end
    evolution_alg = TDVP2(; trscheme=truncrank(D_evolution))
    for completed in start_step:n_steps
        if completed > start_step
            println("Currently at step $(completed + 1)")
            ψ_window, _ = timestep(ψ_window, ham, (completed - 1) * dt, dt, evolution_alg)
        end
        if isnothing(saved) || completed > start_step
            for i in 1:L-1
                energy_exp[completed+1, i] = real(expectation_value(ψ_window, (i, i + 1) => ham_density)) - gs_value_energy[i]
            end
            for i in 1:L
                phi_sq_exp[completed+1, i] = real(expectation_value(ψ_window, i => ϕ2)) - gs_value_phi_sq[i]
            end
        end
        if completed == start_step || completed == n_steps || (interval > 0 && completed % interval == 0)
            save_collision_checkpoint(directory, ψ_window, completed, parsed_args, reference, energy_exp, phi_sq_exp)
        end
    end
    times = (0:n_steps) .* dt
    save_collision_results(parsed_args, D_evolution, step(momenta), times, energy_exp, phi_sq_exp)
end

"Write the heatmaps and their underlying time histories."
function save_collision_results(parameters, D_evolution, Δp, times, energy_exp, phi_sq_exp)
    D, n_steps, dt = parameters["bond_dimension"], parameters["n_steps"], parameters["dt"]
    μ0_sq, λ0, d = parameters["mu_sq"], parameters["lambda"], parameters["local_dim"]
    σ_p = parameters["sigma_p"]
    output_root = abspath(parameters["output_dir"])
    L = size(phi_sq_exp, 2)
    energy_plot = heatmap(
        1:(L - 1), times, energy_exp[:, 1:(L - 1)]; dpi=600,
        xlabel=L"Lattice bond $n$", ylabel=L"Lattice time $t$",
        title=L"$E - E_{vac}$"
    )
    phi_sq_plot = heatmap(
        1:L, times, phi_sq_exp; dpi=600,
        xlabel=L"Lattice site $n$", ylabel=L"Lattice time $t$",
        title=L"$\phi^2 - (\phi^2)_{vac}$"
    )

    plot_dir = joinpath(output_root, "plots")
    data_dir = joinpath(output_root, "data")
    mkpath(plot_dir)
    mkpath(data_dir)

    filename = replace("scattering_infinite_dp_$(Δp)_sigma_p_$(σ_p)_n_steps_$(n_steps)_mu0sq_$(μ0_sq)_lam_$(λ0)_d_$(d)_D_$(D)_Dmax_$(D_evolution)_dt_$(dt)", '.' => 'p', '-' => 'm')
    energy_image_path = joinpath(plot_dir, "$(filename)_energy.png")
    phi_sq_image_path = joinpath(plot_dir, "$(filename)_phi_sq.png")

    savefig(energy_plot, energy_image_path)
    savefig(phi_sq_plot, phi_sq_image_path)
    println("Plot saved.")

    energy_path = joinpath(data_dir, "energy_$(filename).jld2")
    phi_sq_path = joinpath(data_dir, "phi_sq_$(filename).jld2")
    @save energy_path energy_exp times
    @save phi_sq_path phi_sq_exp times
    println("Data saved.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
