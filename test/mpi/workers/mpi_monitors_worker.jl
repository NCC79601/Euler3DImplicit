using Euler3DImplicit
using Euler3DImplicit: MPI, SVector, build_local_distributed_mesh, evaluate_monitors,
                       extract_partition_submeshes, match_periodic_interfaces,
                       parse_monitors, partition_mesh, resolve_monitors

function run_monitors_worker()
    MPI.Init()
    try
        comm = MPI.COMM_WORLD
        rank = MPI.Comm_rank(comm)
        cfg_path = joinpath(
            @__DIR__,
            "..",
            "..",
            "..",
            "examples",
            "bump_channel_flow",
            "bump_channel_flow_config.yml"
        )
        base_cfg = load_config(cfg_path)
        mons = parse_monitors([
            Dict("name" => "p_in_int", "type" => "surface_integral", "field" => "pressure",
                "patch_name" => ["FlowDomain.Inlet"]),
            Dict("name" => "p_out_area", "type" => "area_average", "field" => "pressure",
                "patch_name" => ["FlowDomain.Outlet"]),
            Dict("name" => "mdot_in", "type" => "mass_flow",
                "patch_name" => ["FlowDomain.Inlet"]),
            Dict("name" => "p0_out", "type" => "mass_flow_average",
                "field" => "total_pressure", "patch_name" => ["FlowDomain.Outlet"]),
            Dict("name" => "p0_in", "type" => "mass_flow_average",
                "field" => "total_pressure", "patch_name" => ["FlowDomain.Inlet"]),
            Dict("name" => "bump_fz", "type" => "force",
                "patch_name" => ["FlowDomain.Wall_bump"], "direction" => [0.0, 0.0, 1.0]),
            Dict("name" => "p_out_ksmax", "type" => "surface_ks_max",
                "field" => "pressure", "patch_name" => ["FlowDomain.Outlet"], "ks_rho" =>
                    50.0),
            Dict("name" => "M_vol_avg", "type" => "volume_average", "field" => "mach"),
            Dict("name" => "M_vol_ksmin", "type" => "volume_ks_min",
                "field" => "mach", "ks_rho" => 40.0),
            Dict("name" => "p0_ratio", "type" => "ratio",
                "numerator" => "p0_out", "denominator" => "p0_in")
        ])
        cfg = SimulationConfig(
            base_cfg.metadata,
            base_cfg.mesh,
            base_cfg.physics,
            base_cfg.solver,
            base_cfg.output,
            mons
        )

        dmesh = distribute_mesh(cfg, comm)
        disc = build_spatial_discretization(dmesh, cfg, comm)
        pitch_y = 0.3 / disc.ref.L_ref
        U = Matrix{Float64}(undef, 5, dmesh.n_local)
        for i in 1:(dmesh.n_owned)
            x = disc.geom.coords[1, i]
            y = disc.geom.coords[2, i]
            z = disc.geom.coords[3, i]
            phase = 2π * y / pitch_y
            W_i = SVector(
                1.0 + 0.06 * sin(phase) * cos(π * z),
                0.04 * cos(phase) * sin(π * x),
                0.03 * sin(phase),
                0.35 + 0.1 * z + 0.02 * cos(phase),
                0.95 - 0.14 * z + 0.03 * sin(phase)
            )
            Ui = primitive_to_conservative(W_i, disc.gas)
            for c in 1:5
                U[c, i] = Ui[c]
            end
        end
        halo_exchange!(U, disc.halo_plan, comm)

        resolved, topo_order = resolve_monitors(dmesh, disc, cfg, comm)
        vals_mpi = evaluate_monitors(resolved, topo_order, U, disc, comm)

        if rank == 0
            mesh_s = read_mesh(cfg)
            mps_s = match_periodic_interfaces(mesh_s, cfg)
            red_s, part_s = partition_mesh(mesh_s, mps_s, 1)
            sub_s = extract_partition_submeshes(mesh_s, red_s, part_s, 1)[1]
            dmesh_s = build_local_distributed_mesh(sub_s, red_s.n_dofs)
            disc_s = build_spatial_discretization(dmesh_s, cfg)
            U_s = Matrix{Float64}(undef, 5, dmesh_s.n_local)
            for i in 1:(dmesh_s.n_owned)
                x = disc_s.geom.coords[1, i]
                y = disc_s.geom.coords[2, i]
                z = disc_s.geom.coords[3, i]
                phase = 2π * y / pitch_y
                W_i = SVector(
                    1.0 + 0.06 * sin(phase) * cos(π * z),
                    0.04 * cos(phase) * sin(π * x),
                    0.03 * sin(phase),
                    0.35 + 0.1 * z + 0.02 * cos(phase),
                    0.95 - 0.14 * z + 0.03 * sin(phase)
                )
                Ui = primitive_to_conservative(W_i, disc_s.gas)
                for c in 1:5
                    U_s[c, i] = Ui[c]
                end
            end
            halo_exchange!(U_s, disc_s.halo_plan, MPI.COMM_NULL)
            res_s, topo_s = resolve_monitors(dmesh_s, disc_s, cfg)
            vals_ser = evaluate_monitors(res_s, topo_s, U_s, disc_s)
            for k in eachindex(mons)
                rel = abs(vals_mpi[k] - vals_ser[k]) / max(abs(vals_ser[k]), 1.0)
                @assert rel < 1.0e-12 "Monitor $(mons[k].name) MPI mismatch: mpi=$(vals_mpi[k]) vs ser=$(vals_ser[k])"
            end
        end
    finally
        MPI.Finalize()
    end
end

run_monitors_worker()
