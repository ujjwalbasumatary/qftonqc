module Phi4CheckpointTests

using Test, JLD2, LinearAlgebra, MPSKit

module Collision
include(joinpath(@__DIR__, "..", "models", "phi4", "scripts", "collide_wavepackets.jl"))
end

@testset "Continuing a scalar collision from its saved state" begin
    mktempdir() do root
        full, resumed = joinpath(root, "full"), joinpath(root, "resumed")
        Collision.main([
            "--output_dir", full, "--n_steps", "3", "--checkpoint_interval", "2",
            "--dt", "0.05", "--local_dim", "3", "--bond_dimension", "2",
            "--delta_p", "1.5", "--momentum", "1.5", "--sigma_p", "0.8",
            "--lambda", "1.5",
        ])
        directory = only(readdir(joinpath(full, "checkpoints"); join=true))
        @test readdir(directory) == ["step_000000.jld2", "step_000002.jld2", "step_000003.jld2"]
        restart = joinpath(directory, "step_000002.jld2")
        start = load(restart)
        @test start["step"] == 2
        @test start["time"] ≈ 0.1
        @test size(start["energy_exp"]) == size(start["phi_sq_exp"]) == (3, 8)

        Collision.main(["--resume", restart, "--output_dir", resumed, "--n_steps", "3"])
        new_directory = only(readdir(joinpath(resumed, "checkpoints"); join=true))
        actual = load(joinpath(new_directory, "step_000003.jld2"))
        expected = load(joinpath(directory, "step_000003.jld2"))
        @test actual["step"] == 3
        @test actual["time"] ≈ 0.15
        @test actual["parameters"]["lambda"] == 1.5
        for key in ("energy_exp", "phi_sq_exp")
            @test actual[key][1:3, :] == start[key]
            @test actual[key] ≈ expected[key] atol=1e-9
        end
        left, right = actual["state"], expected["state"]
        @test left isa WindowMPS
        @test norm(left) ≈ norm(right) atol=1e-10
        @test abs(dot(left, right)) / (norm(left) * norm(right)) ≈ 1 atol=1e-10
    end
end

end
