/*
 * OpenMP Parallel Prime Number Generator (Segmented Sieve)
 * ---------------------------------------------------------
 * This program generates all prime numbers up to N using a segmented
 * Sieve of Eratosthenes, parallelized with OpenMP for shared-memory systems.
 *
 * Key points:
 *  - First, compute all base primes up to sqrt(N) sequentially (small overhead).
 *  - Split the full range [0..N] into fixed-size segments.
 *  - Each thread gets its own segment to mark composites using the base primes.
 *  - This avoids false sharing and minimizes synchronization costs.
 *
 * Advantages:
 *  - Lower memory usage than a single giant sieve array.
 *  - Cache-friendly because each thread works on a small, contiguous block.
 *  - Scales well up to the number of physical CPU cores.
 *
 * Author(s): Gazal Garg, Tanvir Singh
 * Date: 15 August 2025
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// Utility function to print timing results in milliseconds
static void reportTime(const char *msg, double span)
{
    printf("%-20s : %8.3f ms\n", msg, span * 1000.0);
}

// Build a list of base primes up to R (≈ sqrt(N)), sequentially
// This is the initial step before parallelizing the main sieve.
static int build_base(unsigned int R, unsigned int *base)
{
    unsigned char *mark = (unsigned char *)malloc((size_t)(R + 1));
    for (unsigned int i = 0; i <= R; ++i)
        mark[i] = 1;

    mark[0] = mark[1] = 0;
    unsigned int r = (unsigned int)floor(sqrt((double)R));

    // Standard sieve marking for base primes
    for (unsigned int p = 2; p <= r; ++p)
        if (mark[p])
            for (unsigned int m = p * p; m <= R; m += p)
                mark[m] = 0;

    // Copy found base primes into 'base' array
    int k = 0;
    for (unsigned int i = 2; i <= R; ++i)
        if (mark[i])
            base[k++] = i;

    free(mark);
    return k; // return number of base primes found
}

// Segmented sieve parallelized with OpenMP
// Each thread processes independent segments of size segSize.
static int sieve_omp(unsigned int N, unsigned int segSize, int threads)
{
    if (N < 2)
        return 0;

    // Build base primes up to sqrt(N)
    unsigned int R = (unsigned int)floor(sqrt((double)N));
    unsigned int *base = (unsigned int *)malloc((size_t)(R + 1) * sizeof(unsigned int));
    int baseCount = build_base(R, base);

    unsigned long long count = 0ULL;
    unsigned int numSeg = (N + segSize) / segSize; // ceil(N / segSize)

#pragma omp parallel if (threads != 0) num_threads(threads)
    {
        // Private buffer for each thread’s segment
        unsigned char *seg = (unsigned char *)malloc(segSize);
        unsigned long long local = 0ULL;

        // Distribute segments statically among threads
#pragma omp for schedule(static)
        for (int s = 0; s < (int)numSeg; ++s)
        {
            unsigned int L = (unsigned int)((unsigned long long)s * segSize);
            unsigned int Rr = (unsigned int)((unsigned long long)L + segSize - 1);
            if (Rr > N)
                Rr = N;

            unsigned int len = Rr - L + 1;

            // Initialize all numbers in this segment as prime
            for (unsigned int i = 0; i < len; ++i)
                seg[i] = 1;

            // Handle small special cases at start of range
            if (L == 0)
            {
                if (len > 0)
                    seg[0] = 0; // 0 is not prime
                if (len > 1)
                    seg[1] = 0; // 1 is not prime
            }
            if (L == 1)
                seg[0] = 0; // If segment starts at 1

            // Mark composites using precomputed base primes
            for (int bi = 0; bi < baseCount; ++bi)
            {
                unsigned int p = base[bi];
                unsigned long long pp = (unsigned long long)p * (unsigned long long)p;
                if (pp > Rr)
                    break;

                // First multiple of p in [L..Rr]
                unsigned long long start = ((L + p - 1) / p) * (unsigned long long)p;
                if (start < pp)
                    start = pp;

                // Mark all multiples of p in this segment
                for (unsigned long long m = start; m <= Rr; m += p)
                    seg[(unsigned int)(m - L)] = 0;
            }

            // Count primes in this segment
            for (unsigned int i = 0; i < len; ++i)
                if (seg[i] && (L + i) >= 2)
                    ++local;
        }

        // Combine counts from all threads
#pragma omp atomic
        count += local;

        free(seg);
    }

    free(base);
    return (int)count;
}

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 4)
    {
        fprintf(stderr, "%s : invalid number of arguments\nUsage: %s N [segment_size] [threads]\n", argv[0], argv[0]);
        return 1;
    }

    unsigned int N = (unsigned int)strtoul(argv[1], NULL, 10);
    unsigned int segSize = (argc >= 3 ? (unsigned int)strtoul(argv[2], NULL, 10) : (1u << 20));
    int threads = (argc == 4 ? atoi(argv[3]) : 0);

    printf("=== OpenMP Prime Generator ===\n");
    printf("N = %u | Segment Size = %u | Threads = %d\n", N, segSize, threads);

    clock_t t0 = clock();
    int count = sieve_omp(N, segSize, threads);
    clock_t t1 = clock();

    reportTime("Sieve (OpenMP)", (double)(t1 - t0) / CLOCKS_PER_SEC);
    printf("Prime Count         : %d\n", count);
    printf("===================================\n");

    return 0;
}