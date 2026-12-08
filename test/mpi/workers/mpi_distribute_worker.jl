using Euler3DImplicit
using Euler3DImplicit: MPI, compute_gcl_residuals

function run_worker()
    MPI.Init()
    try
        comm = MPI.COMM_WORLD
        rank = MPI.Comm_rank(comm)
        n_ranks = MPI.Comm_size(comm)

        cfg_path = joinpath(
            @__DIR__,
            "..",
            "..",
            "..",
            "examples",
            "bump_channel_flow",
            "bump_channel_flow_config.yml"
        )
        cfg = load_config(cfg_path)
        dmesh = distribute_mesh(cfg, comm)

        @assert dmesh.rank == rank
        @assert dmesh.n_ranks == n_ranks
        @assert dmesh.n_global_dofs == 6803 - 527

        # 1. Verify owned-node GCL residual on each rank.
        gcl = compute_gcl_residuals(dmesh.topo, dmesh.geom)
        owned_gcl = maximum(abs, @view gcl[:, 1:(dmesh.n_owned)])
        @assert owned_gcl < 1.0e-14 "Rank $rank owned GCL failed: $owned_gcl"

        # 2. Verify global volume conservation across MPI ranks.
        local_vol = sum(@view dmesh.geom.volumes[1:(dmesh.n_owned)])
        global_vol = MPI.Allreduce(local_vol, +, comm)
        expected_vol = 0.059211710562542735
        @assert abs(global_vol - expected_vol) / expected_vol < 1.0e-14

        # 3. Verify halo_exchange! on an analytical y-periodic 5-component vector field.
        pitch_y = 0.3
        field = zeros(Float64, 5, dmesh.n_local)
        for i in 1:(dmesh.n_owned)
            x, y, z = dmesh.geom.coords[1, i], dmesh.geom.coords[2, i],
            dmesh.geom.coords[3, i]
            field[1, i] = 1.0 + x
            field[2, i] = sin(2π * y / pitch_y)
            field[3, i] = cos(2π * y / pitch_y)
            field[4, i] = z^2
            field[5, i] = x + 2.0 * z
        end
        halo_exchange!(field, dmesh.halo_plan, comm)

        max_halo_err = 0.0
        for i in 1:(dmesh.n_local)
            x, y, z = dmesh.geom.coords[1, i], dmesh.geom.coords[2, i],
            dmesh.geom.coords[3, i]
            exact = (
                1.0 + x,
                sin(2π * y / pitch_y),
                cos(2π * y / pitch_y),
                z^2,
                x + 2.0 * z
            )
            for c in 1:5
                max_halo_err = max(max_halo_err, abs(field[c, i] - exact[c]))
            end
        end
        @assert max_halo_err < 5.0e-14 "Rank $rank halo_exchange! error: $max_halo_err"

        # 4. Verify exact adjoint inner-product identity: <Y, H(X)> == <H'(Y), X>.
        X = zeros(Float64, 5, dmesh.n_local)
        for i in 1:(dmesh.n_owned), c in 1:5

            X[c, i] = sin(0.37 * i + 1.13 * c + 0.7 * rank)
        end
        HX = copy(X)
        halo_exchange!(HX, dmesh.halo_plan, comm)

        Y = Matrix{Float64}(undef, 5, dmesh.n_local)
        for i in 1:(dmesh.n_local), c in 1:5

            Y[c, i] = cos(0.53 * i - 0.91 * c + 1.3 * rank)
        end
        lhs_local = sum(Y .* HX)
        lhs = MPI.Allreduce(lhs_local, +, comm)

        HtY = copy(Y)
        halo_accumulate!(HtY, dmesh.halo_plan, comm)
        rhs_local = sum(HtY .* X)
        rhs = MPI.Allreduce(rhs_local, +, comm)
        @assert abs(lhs - rhs) <= 1.0e-12 * max(1.0, abs(lhs)) "Adjoint mismatch: $lhs vs $rhs"

        # 5. Verify gather_owned_field reconstructs global DOF field on rank 0.
        gathered = gather_owned_field(field, dmesh, comm)
        if rank == 0
            @assert gathered !== nothing
            @assert size(gathered) == (5, dmesh.n_global_dofs)
        else
            @assert gathered === nothing
        end
    finally
        MPI.Finalize()
    end
end

run_worker()
