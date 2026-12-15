using Test
using Euler3DImplicit: MPI, build_local_distributed_mesh, compute_gcl_residuals,
                       compute_median_dual, extract_partition_submeshes,
                       match_periodic_interfaces, n_edges, partition_mesh

isdefined(@__MODULE__, :BUMP_FLOW_CONFIG) ||
    include(joinpath(@__DIR__, "..", "test_resources.jl"))

@testset "Metis Partitioning, 1-Ring Halo & RCMK" begin
    cfg = load_config(BUMP_FLOW_CONFIG)
    mesh = read_mesh(cfg)
    mappings = match_periodic_interfaces(mesh, cfg)
    _, serial_geom = compute_median_dual(mesh)
    total_serial_vol = sum(serial_geom.volumes)

    for np in (1, 2, 4)
        @testset "n_parts = $np" begin
            red, dof_part = partition_mesh(mesh, mappings, np)
            @test red.n_raw == 6803
            @test red.n_dofs == 6803 - 527

            # Verify periodic master/slave pairs share the exact same DOF & partition.
            mp = mappings[1]
            for k in eachindex(mp.master_nodes)
                m = mp.master_nodes[k]
                s = mp.slave_nodes[k]
                @test red.dof_id[m] == red.dof_id[s]
                @test dof_part[red.dof_id[m]] == dof_part[red.dof_id[s]]
            end

            subs = extract_partition_submeshes(mesh, red, dof_part, np)
            @test length(subs) == np
            @test sum(s -> s.n_owned, subs) == red.n_dofs

            # Verify symmetric send/recv count consistency across every pair of partitions.
            for p in 1:np
                plan_p = subs[p].halo_plan
                for (idx_s, target_rank) in enumerate(plan_p.send_ranks)
                    q = target_rank + 1
                    plan_q = subs[q].halo_plan
                    pos_r = findfirst(==(p - 1), plan_q.recv_ranks)
                    @test pos_r !== nothing
                    @test length(plan_p.send_indices[idx_s]) ==
                          length(plan_q.recv_indices[pos_r])
                    @test all(i -> 1 <= i <= plan_p.n_owned, plan_p.send_indices[idx_s])
                    @test all(
                        i -> (plan_q.n_owned + 1) <= i <= plan_q.n_local,
                        plan_q.recv_indices[pos_r]
                    )
                end
            end

            # Verify RCMK permutation, owned volumes, and owned GCL closure per partition.
            owned_vol_sum = 0.0
            for p in 1:np
                dmesh = build_local_distributed_mesh(subs[p], red.n_dofs)
                @test length(dmesh.old2new) == dmesh.n_local
                @test length(dmesh.new2old) == dmesh.n_local
                @test dmesh.old2new[dmesh.new2old] == collect(1:(dmesh.n_local))
                @test dmesh.new2old[(dmesh.n_owned + 1):(dmesh.n_local)] ==
                      collect((dmesh.n_owned + 1):(dmesh.n_local))

                gcl = compute_gcl_residuals(dmesh.topo, dmesh.geom)
                owned_gcl_max = maximum(abs, @view gcl[:, 1:(dmesh.n_owned)])
                @test owned_gcl_max < 1.0e-14

                owned_vol_sum += sum(@view dmesh.geom.volumes[1:(dmesh.n_owned)])
                @test all(>(0.0), @view dmesh.geom.volumes[1:(dmesh.n_owned)])
                @test dmesh.n_active_edges <= n_edges(dmesh.topo)
                if np == 1 && p == 1
                    @test occursin("DistributedMesh{Float64}(", sprint(show, dmesh))
                    @test occursin("HaloPlan(", sprint(show, dmesh.halo_plan))
                    U_halo = zeros(Float64, 5, dmesh.n_local)
                    halo_exchange!(U_halo, dmesh.halo_plan, MPI.COMM_NULL)
                    @test (@allocated halo_exchange!(
                        U_halo, dmesh.halo_plan, MPI.COMM_NULL)) == 0
                end
            end
            @test abs(owned_vol_sum - total_serial_vol) / total_serial_vol < 1.0e-14
        end
    end
end
