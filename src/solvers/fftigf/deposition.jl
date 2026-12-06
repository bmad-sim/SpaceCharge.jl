# Closed upper faces belong to the last cell, with weight 1 on its upper node.
@inline function _cell(x, lo, inv_delta, n)
    u = (x - lo) * inv_delta
    i = floor(Int, u)
    return i < n - 1 ? (i, u - i) : (n - 2, one(x))
end

# Only the sum is needed. Backends can specialize this update without changing CIC.
@inline function _deposit_add!(rho, charge, i, j, k, ::Nothing)
    @inbounds Atomix.@atomic rho[i, j, k] += charge
    return nothing
end

@inline function _deposit_add!(rho, charge, i, j, k, partial::Int)
    @inbounds Atomix.@atomic rho[i, j, k, partial] += charge
    return nothing
end

"""
    deposit_particle!(rho, particle_x, particle_y, particle_z, particle_q, min_bounds, inv_delta; use_atomic=false)

Deposit a particle's charge onto eight neighboring nodes using CIC weights.
"""
@inline function deposit_particle!(
    rho,
    particle_x,
    particle_y,
    particle_z,
    particle_q,
    min_bounds,
    inv_delta;
    use_atomic::Bool=false, partial=nothing
)
    ix, dx = _cell(particle_x, min_bounds[1], inv_delta[1], size(rho, 1))
    iy, dy = _cell(particle_y, min_bounds[2], inv_delta[2], size(rho, 2))
    iz, dz = _cell(particle_z, min_bounds[3], inv_delta[3], size(rho, 3))

    # --- 4. Pre-calculate weight components ---
    w_x0 = 1 - dx
    w_x1 = dx
    w_y0 = 1 - dy
    w_y1 = dy
    w_z0 = 1 - dz
    w_z1 = dz

    charge = particle_q

    # --- 5. Deposit charge to all 8 neighboring grid points ---
    @inbounds begin
        if use_atomic
            # Use atomic operations for thread safety (GPU)
            _deposit_add!(rho, charge * w_x0 * w_y0 * w_z0, ix + 1, iy + 1, iz + 1, partial)
            _deposit_add!(rho, charge * w_x1 * w_y0 * w_z0, ix + 2, iy + 1, iz + 1, partial)
            _deposit_add!(rho, charge * w_x0 * w_y1 * w_z0, ix + 1, iy + 2, iz + 1, partial)
            _deposit_add!(rho, charge * w_x1 * w_y1 * w_z0, ix + 2, iy + 2, iz + 1, partial)
            _deposit_add!(rho, charge * w_x0 * w_y0 * w_z1, ix + 1, iy + 1, iz + 2, partial)
            _deposit_add!(rho, charge * w_x1 * w_y0 * w_z1, ix + 2, iy + 1, iz + 2, partial)
            _deposit_add!(rho, charge * w_x0 * w_y1 * w_z1, ix + 1, iy + 2, iz + 2, partial)
            _deposit_add!(rho, charge * w_x1 * w_y1 * w_z1, ix + 2, iy + 2, iz + 2, partial)
        else
            # Direct assignment for single-threaded CPU
            rho[ix + 1, iy + 1, iz + 1] += charge * w_x0 * w_y0 * w_z0
            rho[ix + 2, iy + 1, iz + 1] += charge * w_x1 * w_y0 * w_z0
            rho[ix + 1, iy + 2, iz + 1] += charge * w_x0 * w_y1 * w_z0
            rho[ix + 2, iy + 2, iz + 1] += charge * w_x1 * w_y1 * w_z0
            rho[ix + 1, iy + 1, iz + 2] += charge * w_x0 * w_y0 * w_z1
            rho[ix + 2, iy + 1, iz + 2] += charge * w_x1 * w_y0 * w_z1
            rho[ix + 1, iy + 2, iz + 2] += charge * w_x0 * w_y1 * w_z1
            rho[ix + 2, iy + 2, iz + 2] += charge * w_x1 * w_y1 * w_z1
        end
    end
end

# Inactive coordinates and charges are never loaded.
@inline function _deposit_one!(rho, x, y, z, q, i, lo, inv_delta, mask, atomic)
    if _is_included(mask, i)
        @inbounds xi, yi, zi, qi = x[i], y[i], z[i], q[i]
        deposit_particle!(rho, xi, yi, zi, qi, lo, inv_delta; use_atomic=atomic)
    end
    return nothing
end

@kernel function deposit_kernel!(rho, x, y, z, q, lo, inv_delta, mask)
    i = @index(Global, Linear)
    _deposit_one!(rho, x, y, z, q, i, lo, inv_delta, mask, true)
end

# Privatized deposition uses partial grids to distribute atomic updates across independent
# addresses. Limit the scratch footprint so clearing and merging grids stay cheap.
function _gpu_deposit_partial_count(mesh, n)
    ncells = length(mesh.rho)
    bytes = ncells * sizeof(eltype(mesh.rho))
    moderate = max(1, min(4, div(8 * 1024^2, bytes), div(n, 2 * ncells)))
    dense = prevpow(2, max(1, min(16, div(16 * 1024^2, bytes), div(n, 8 * ncells))))
    return max(moderate, dense)
end

@kernel function deposit_privatized_kernel!(rho, x, y, z, q, lo, inv_delta, mask, npartials)
    i = @index(Global, Linear)
    group = @index(Group, Linear)
    if _is_included(mask, i)
        @inbounds xi, yi, zi, qi = x[i], y[i], z[i], q[i]
        partial = rem(group - 1, npartials) + 1
        deposit_particle!(rho, xi, yi, zi, qi, lo, inv_delta;
                          use_atomic=true, partial=partial)
    end
end

@kernel function _merge_deposit_partials!(rho, scratch, ncells, npartials)
    i = @index(Global, Linear)
    charge = zero(eltype(rho))
    @inbounds for r in 0:npartials-1
        charge += scratch[i + r * ncells]
    end
    @inbounds rho[i] += charge
end

function _deposit_privatized!(mesh, x, y, z, q, mask, npartials)
    nx, ny, nz = size(mesh.rho)
    scratch = mesh._deposit_workspace
    dims = (nx, ny, nz, npartials)
    if !(scratch isa typeof(mesh.efield)) || size(scratch) != dims
        scratch = similar(mesh.rho, dims)
        mesh._deposit_workspace = scratch
    end
    fill!(scratch, zero(eltype(scratch)))
    backend = get_backend(mesh.rho)
    deposit_privatized_kernel!(backend)(scratch, x, y, z, q, mesh.min_bounds,
        inv.(mesh.delta), mask, npartials; ndrange=length(x), workgroupsize=128)
    _merge_deposit_partials!(backend)(mesh.rho, scratch, length(mesh.rho), npartials;
        ndrange=length(mesh.rho), workgroupsize=256)
    return nothing
end

function deposit_gpu!(mesh, x, y, z, q, mask)
    isempty(x) && return nothing
    npartials = _gpu_deposit_partial_count(mesh, length(x))
    npartials > 1 && return _deposit_privatized!(mesh, x, y, z, q, mask, npartials)
    deposit_kernel!(get_backend(mesh.rho))(mesh.rho, x, y, z, q,
        mesh.min_bounds, inv.(mesh.delta), mask;
        ndrange=length(x), workgroupsize=256)
    return nothing
end

function deposit_vectorized!(mesh, x, y, z, q, mask=nothing)
    inv_delta = inv.(mesh.delta)
    @inbounds for i in eachindex(x)
        _deposit_one!(mesh.rho, x, y, z, q, i, mesh.min_bounds,
                      inv_delta, mask, false)
    end
    return nothing
end

# Private grids avoid atomic contention for CPU deposition. Keep the additional
# storage bounded and use enough particles per chunk to amortize clearing and
# reducing a full grid. These conservative cutoffs do not affect the result.
const _DEPOSIT_MAX_SCRATCH_BYTES = 64 * 1024 * 1024
const _DEPOSIT_MIN_PARTICLES_PER_CHUNK = 16_384
const _DEPOSIT_MIN_PARTICLES_PER_EXTRA_CHUNK = 131_072
const _DEPOSIT_PARALLEL_SCRATCH_TARGET = 32 * 1024 * 1024

function _deposit_chunk_count(nparticles, ncells, element_bytes, nthreads)
    bytes_per_grid = ncells * element_bytes
    memory_chunks = div(_DEPOSIT_MAX_SCRATCH_BYTES, bytes_per_grid)
    # Preserve inexpensive small-batch threading. Use additional cores only
    # when there is enough particle work to amortize the extra private grids.
    small_batch = min(8, div(nparticles, max(_DEPOSIT_MIN_PARTICLES_PER_CHUNK, cld(ncells, 4))))
    large_batch = div(nparticles, max(_DEPOSIT_MIN_PARTICLES_PER_EXTRA_CHUNK, cld(ncells, 16)))
    parallel_chunks = max(8, min(32, div(_DEPOSIT_PARALLEL_SCRATCH_TARGET, bytes_per_grid)))
    return max(1, min(nthreads, memory_chunks, parallel_chunks, max(small_batch, large_batch)))
end

function _get_deposit_workspace!(mesh::FFTIGF{T}, nchunks) where {T}
    scratch = mesh._deposit_workspace
    if scratch === nothing || length(scratch) < nchunks || size(first(scratch)) != size(mesh.rho)
        scratch = [Array{T,3}(undef, size(mesh.rho)) for _ in 1:nchunks]
        mesh._deposit_workspace = scratch
    end
    return scratch
end

function _deposit_threaded!(mesh, particles_x, particles_y, particles_z, particles_q, scratch, nchunks, mask=nothing)
    n = length(particles_x)
    bounds, inv_delta = mesh.min_bounds, inv.(mesh.delta)
    # Scratch belongs to the logical chunk, not the worker thread. Task
    # migration and calls from a non-primary Julia thread are therefore safe.
    Threads.@threads for chunk in 1:nchunks
        grid = scratch[chunk]
        fill!(grid, zero(eltype(grid)))
        first_particle = div(n * (chunk - 1), nchunks) + 1
        last_particle = div(n * chunk, nchunks)
        @inbounds for i in first_particle:last_particle
            _deposit_one!(grid, particles_x, particles_y, particles_z, particles_q,
                          i, bounds, inv_delta, mask, false)
        end
    end
    rho = mesh.rho
    # All contributions for each cell are reduced in a fixed chunk order.
    # The existing mesh is retained when deposit!(...; clear=false) is used.
    Threads.@threads for block in 1:nchunks
        first_cell = div(length(rho) * (block - 1), nchunks) + 1
        last_cell = div(length(rho) * block, nchunks)
        @inbounds @simd for cell in first_cell:last_cell
            charge = zero(eltype(rho))
            for chunk in 1:nchunks
                charge += scratch[chunk][cell]
            end
            rho[cell] += charge
        end
    end
    return nothing
end

function deposit_cpu!(mesh, particles_x, particles_y, particles_z, particles_q, mask)
    # Retain the serial generic-array path; private scratch is ordinary dense
    # CPU storage, as are the normal FFTIGF CPU arrays.
    nchunks = mesh.rho isa Array && isbitstype(eltype(mesh.rho)) ? _deposit_chunk_count(length(particles_x),
        length(mesh.rho), sizeof(eltype(mesh.rho)), Threads.nthreads()) : 1
    if nchunks == 1
        deposit_vectorized!(mesh, particles_x, particles_y, particles_z, particles_q, mask)
    else
        scratch = _get_deposit_workspace!(mesh, nchunks)
        _deposit_threaded!(mesh, particles_x, particles_y, particles_z, particles_q,
                           scratch, nchunks, mask)
    end
    return nothing
end

function _deposit!(mesh, x, y, z, q, mask; clear=true)
    clear && fill!(mesh.rho, zero(eltype(mesh.rho)))
    if get_backend(mesh.rho) isa CPU
        deposit_cpu!(mesh, x, y, z, q, mask)
    else
        deposit_gpu!(mesh, x, y, z, q, mask)
    end
    return nothing
end
