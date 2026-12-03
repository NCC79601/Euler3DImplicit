using Test
using Euler3DImplicit
using Euler3DImplicit: MPI

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_ranks = MPI.Comm_size(comm)

cfg_path = joinpath(
    @__DIR__, "..", "..", "..", "examples", "bump_channel_flow", "bump_channel_flow_config.yml"
)
cfg = load_config(cfg_path)

tmp_dir = rank == 0 ? mktempdir() : ""
tmp_dir = MPI.bcast(tmp_dir, 0, comm)

sim = run_simulation(cfg, comm; print_stdout = false, output_dir = tmp_dir)
bi = compute_boundary_integrals(sim.U, sim.disc, comm)
_, local_cells = Euler3DImplicit._collect_local_physical_cells(sim.dmesh)
total_cells = MPI.Allreduce(length(local_cells), +, comm)
g_U_mpi = gather_owned_field(sim.U, sim.dmesh, comm)

MPI.Barrier(comm)

if rank == 0
    raw_global = read_mesh(cfg)
    @test sim.result.converged
    @test sim.result.final_rel_R <= 1.0e-10
    @test total_cells == n_cells(raw_global)

    mdot_in = bi["inlet"].mass_flow
    mdot_out = bi["outlet"].mass_flow
    @test abs(mdot_in + mdot_out) / abs(mdot_in) < 1.0e-9
    @test bi["inlet"].mean_p0 ≈ 101325.0 rtol = 1.0e-3
    @test bi["inlet"].mean_T0 ≈ 300.0 rtol = 1.0e-3
    @test bi["outlet"].mean_p ≈ 80000.0 rtol = 1.0e-3

    @test isfile(joinpath(tmp_dir, "bump_channel_flow.pvtu"))
    for p in 1:n_ranks
        part_vtu = joinpath(tmp_dir, "bump_channel_flow", "bump_channel_flow_$(p).vtu")
        @test isfile(part_vtu)
        @test filesize(part_vtu) > 0
    end
    @test isfile(joinpath(tmp_dir, "solver.log"))
    @test isfile(joinpath(tmp_dir, "residuals.csv"))
    @test isfile(joinpath(tmp_dir, "run_meta.json"))

    sim_serial = run_simulation(
        cfg, MPI.COMM_NULL; print_stdout = false, output_dir = joinpath(tmp_dir, "serial_ref")
    )
    g_U_ser = gather_owned_field(sim_serial.U, sim_serial.dmesh, MPI.COMM_NULL)
    rel_diff = maximum(abs, g_U_mpi - g_U_ser) / maximum(abs, g_U_ser)
    @test rel_diff < 1.0e-7

    rm(tmp_dir; recursive = true, force = true)
end

MPI.Finalize()
