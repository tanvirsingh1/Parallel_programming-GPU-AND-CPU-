/*
 * MPI Parallel Prime Number Generator (Scatter/Gather)
 * ----------------------------------------------------
 * This program generates all prime numbers up to N using a parallel,
 * distributed-memory Sieve of Eratosthenes implemented with MPI.
 *
 * Approach:
 *  1. Rank 0 computes base primes up to sqrt(N) sequentially.
 *  2. Rank 0 initializes the full "isPrime" array and divides it into chunks.
 *  3. Chunks are sent to each MPI process via MPI_Scatterv.
 *  4. Each process marks non-primes in its chunk using the shared base primes.
 *  5. All chunks are gathered back to rank 0 with MPI_Gatherv.
 *  6. Rank 0 counts primes and prints results.
 *
 * Key points:
 *  - Block partitioning: each rank gets a contiguous range of integers.
 *  - Broadcast of base primes ensures consistent marking in each process.
 *  - Scatter/Gather makes data flow explicit and easy to follow.
 *
 * Author(s): Gazal Garg, Tanvir Singh
 * Date: 15 August 2025
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

// Build list of base primes up to R (≈ sqrt(N)), sequentially
static int build_base(unsigned int R, unsigned int *base)
{
    unsigned char *mark = (unsigned char *)malloc((size_t)(R + 1));
    for (unsigned int i = 0; i <= R; ++i)
        mark[i] = 1;

    mark[0] = mark[1] = 0;
    unsigned int r = (unsigned int)floor(sqrt((double)R));

    // Mark composites in base prime range
    for (unsigned int p = 2; p <= r; ++p)
        if (mark[p])
            for (unsigned int m = p * p; m <= R; m += p)
                mark[m] = 0;

    // Store found base primes
    int k = 0;
    for (unsigned int i = 2; i <= R; ++i)
        if (mark[i])
            base[k++] = i;

    free(mark);
    return k; // number of base primes found
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0, np = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);

    // Require exactly one argument: N
    if (argc != 2)
    {
        if (rank == 0)
            fprintf(stderr, "Usage: mpirun -np <P> %s <N>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    unsigned int N = (unsigned int)strtoul(argv[1], NULL, 10);
    if (N < 2)
    {
        if (rank == 0)
            printf("Count=0 upto N=%u\n", N);
        MPI_Finalize();
        return 0;
    }

    double t0 = MPI_Wtime();

    unsigned int R = (unsigned int)floor(sqrt((double)N));
    unsigned int *base = NULL;
    int baseCount = 0;

    unsigned char *global = NULL;
    int *sendcounts = NULL, *displs = NULL;
    unsigned int *starts = NULL;

    if (rank == 0)
    {
        // Step 1: Compute base primes
        base = (unsigned int *)malloc((size_t)(R + 1) * sizeof(unsigned int));
        baseCount = build_base(R, base);

        // Step 2: Initialize the global array of flags
        global = (unsigned char *)malloc((size_t)(N + 1));
        for (unsigned int i = 0; i <= N; ++i)
            global[i] = 1;
        global[0] = 0;
        if (N >= 1)
            global[1] = 0;

        // Prepare arrays for Scatterv partitioning
        sendcounts = (int *)malloc(np * sizeof(int));
        displs = (int *)malloc(np * sizeof(int));
        starts = (unsigned int *)malloc(np * sizeof(unsigned int));

        unsigned long long total = (unsigned long long)N + 1ULL;
        unsigned long long chunk = (total + np - 1ULL) / (unsigned long long)np; // ceil

        for (int p = 0; p < np; ++p)
        {
            unsigned long long L = (unsigned long long)p * chunk;
            unsigned long long Rg = ((unsigned long long)p + 1ULL) * chunk - 1ULL;
            if (Rg > N)
                Rg = N;
            if (L > N)
                L = (unsigned long long)N;
            int len = (Rg >= L) ? (int)(Rg - L + 1ULL) : 0;

            starts[p] = (unsigned int)L;
            sendcounts[p] = len;
            displs[p] = (int)L;
        }
    }

    // Step 3: Broadcast base primes to all ranks
    MPI_Bcast(&baseCount, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0)
        base = (unsigned int *)malloc((size_t)baseCount * sizeof(unsigned int));
    if (baseCount > 0)
        MPI_Bcast(base, baseCount, MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    // Step 4: Scatter local segment length and starting index
    int local_len = 0;
    unsigned int L = 0;
    if (rank == 0)
    {
        MPI_Scatter(sendcounts, 1, MPI_INT, &local_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Scatter(starts, 1, MPI_UNSIGNED, &L, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }
    else
    {
        MPI_Scatter(NULL, 1, MPI_INT, &local_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Scatter(NULL, 1, MPI_UNSIGNED, &L, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    // Step 5: Allocate local buffer
    unsigned char *local = NULL;
    if (local_len > 0)
        local = (unsigned char *)malloc((size_t)local_len);

    // Step 6: Scatter actual data (initial flags)
    if (rank == 0)
    {
        MPI_Scatterv(global, sendcounts, displs, MPI_UNSIGNED_CHAR,
                     local, local_len, MPI_UNSIGNED_CHAR,
                     0, MPI_COMM_WORLD);
    }
    else
    {
        MPI_Scatterv(NULL, NULL, NULL, MPI_UNSIGNED_CHAR,
                     local, local_len, MPI_UNSIGNED_CHAR,
                     0, MPI_COMM_WORLD);
    }

    // Step 7: Local sieving
    unsigned int Rr = (local_len > 0) ? (L + (unsigned int)local_len - 1u) : L;
    if (local_len > 0)
    {
        // Handle special cases for 0 and 1
        if (L == 0)
            local[0] = 0;
        if (L <= 1 && Rr >= 1)
            local[1 - L] = 0;

        // Mark composites using base primes
        for (int bi = 0; bi < baseCount; ++bi)
        {
            unsigned int p = base[bi];
            unsigned long long pp = (unsigned long long)p * (unsigned long long)p;
            if (pp > Rr)
                break;

            unsigned long long start = ((L + p - 1) / p) * (unsigned long long)p;
            if (start < pp)
                start = pp;

            for (unsigned long long m = start; m <= Rr; m += p)
                local[(unsigned int)(m - L)] = 0;
        }
    }

    // Step 8: Gather results back to rank 0
    if (rank == 0)
    {
        MPI_Gatherv(local, local_len, MPI_UNSIGNED_CHAR,
                    global, sendcounts, displs, MPI_UNSIGNED_CHAR,
                    0, MPI_COMM_WORLD);
    }
    else
    {
        MPI_Gatherv(local, local_len, MPI_UNSIGNED_CHAR,
                    NULL, NULL, NULL, MPI_UNSIGNED_CHAR,
                    0, MPI_COMM_WORLD);
    }

    // Step 9: Rank 0 counts and prints primes
    if (rank == 0)
    {
        int count = 0;
        for (unsigned int i = 2; i <= N; ++i)
            if (global[i])
                ++count;

        double t1 = MPI_Wtime();
        double elapsed_ms = (t1 - t0) * 1000.0;

        printf("\n=== MPI Prime Generator (Scatter/Gather) ===\n");
        printf("N = %u\n", N);
        printf("Prime Count        : %d\n", count);
        printf("Last 10 Primes     : ");
        int printed = 0;
        for (int i = (int)N; i >= 2 && printed < 10; --i)
            if (global[i])
            {
                printf("%d ", i);
                ++printed;
            }
        printf("\nExecution Time     : %.3f ms with %d ranks\n", elapsed_ms, np);
        printf("============================================\n");
    }

    // Cleanup
    if (local)
        free(local);
    if (rank == 0)
    {
        free(global);
        free(sendcounts);
        free(displs);
        free(starts);
    }
    free(base);
    MPI_Finalize();
    return 0;
}
