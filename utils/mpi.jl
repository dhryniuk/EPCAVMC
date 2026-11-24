export set_mpi


struct MPI_cache{A,B,C}
    comm::A
    rank::B
    nworkers::C
end

Base.display(mpi::MPI_cache) = begin
    println("\nMPI:")
    println("n_worlds\t", mpi.nworkers)
    println("root\t\t", 0)
end

function set_mpi()
    MPI.Init()
    comm=MPI.COMM_WORLD
    return MPI_cache(comm, MPI.Comm_rank(comm), max(1,MPI.Comm_size(comm)))
end

"""
Return the sum of `x` over all ranks of `comm`, or `x` itself when `comm` is `nothing` (no MPI).
"""
_sum_over_ranks(x, comm) = isnothing(comm) ? x : MPI.Allreduce(x, +, comm)
