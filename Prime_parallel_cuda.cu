/*
 * CUDA Parallel Prime Number Generator (Sieve of Eratosthenes)
 * ------------------------------------------------------------
 * This program generates all prime numbers up to N using a GPU-based
 * Sieve of Eratosthenes implemented with CUDA.
 *
 * Approach:
 *  1. Build base primes up to sqrt(N) on the CPU (host).
 *  2. Allocate and initialize a primality flag array on the GPU (device).
 *  3. For each base prime p, launch a GPU kernel to mark all multiples
 *     of p as non-prime in parallel.
 *  4. Copy the results back to the host, count the primes, and print
 *     the last 10 primes along with execution time.
 *
 * Notes:
 *  - One kernel launch per base prime is used for simplicity and clarity.
 *  - This approach is memory-bound; further optimization could batch
 *    primes or use segmented/bitset sieves.
 *  - Execution time is measured using CUDA events for better accuracy.
 *
 * Author(s): Gazal Garg, Tanvir Singh
 * Date: 15 August 2025
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

// Helper macro for CUDA error checking
static inline void check(const char *msg, cudaError_t err)
{
    if (err != cudaSuccess)
        fprintf(stderr, "*** %s: %s ***\n", msg, cudaGetErrorString(err));
}

// GPU kernel: marks multiples of a given prime p starting from 'start'
__global__ void mark_kernel(unsigned char *isPrime, unsigned int N, unsigned int p, unsigned int start)
{
    // Each thread starts at a different offset in the marking process
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long m = (unsigned long long)start + (unsigned long long)idx * p;

    // Stride over the range in steps of (total threads) * p
    while (m <= N)
    {
        isPrime[(unsigned int)m] = 0;
        idx += blockDim.x * gridDim.x;
        m = (unsigned long long)start + (unsigned long long)idx * p;
    }
}

// CPU function: build base primes up to sqrt(N) using sequential sieve
static int build_base(unsigned int R, unsigned int *base)
{
    unsigned char *mark = (unsigned char *)malloc((size_t)(R + 1));
    for (unsigned int i = 0; i <= R; ++i)
        mark[i] = 1;
    mark[0] = mark[1] = 0;

    unsigned int r = (unsigned int)floor(sqrt((double)R));
    for (unsigned int p = 2; p <= r; ++p)
        if (mark[p])
            for (unsigned int m = p * p; m <= R; m += p)
                mark[m] = 0;

    int k = 0;
    for (unsigned int i = 2; i <= R; ++i)
        if (mark[i])
            base[k++] = i;

    free(mark);
    return k;
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "Usage: %s N\n", argv[0]);
        return 1;
    }

    unsigned int N = (unsigned int)strtoul(argv[1], NULL, 10);
    if (N < 2)
    {
        printf("=== CUDA Prime Generator ===\nN = %u\nPrime Count        : 0\nGPU sieve time     : 0.000 ms\n===================================\n", N);
        return 0;
    }

    // Step 1: Build base primes on host
    unsigned int R = (unsigned int)floor(sqrt((double)N));
    unsigned int *base = (unsigned int *)malloc((size_t)(R + 1) * sizeof(unsigned int));
    int baseCount = build_base(R, base);

    // Step 2: Allocate primality flag array on device and initialize to 'true'
    unsigned char *d_isPrime = nullptr;
    check("cudaMalloc isPrime", cudaMalloc(&d_isPrime, (size_t)(N + 1)));
    check("cudaMemset isPrime", cudaMemset(d_isPrime, 1, (size_t)(N + 1)));

    // Mark 0 and 1 as non-prime
    check("memset fix 0", cudaMemset(d_isPrime + 0, 0, 1));
    if (N >= 1)
        check("memset fix 1", cudaMemset(d_isPrime + 1, 0, 1));

    // Step 3: Start GPU timing
    cudaEvent_t evStart, evStop;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    cudaEventRecord(evStart);

    // Step 4: Launch kernel for each base prime
    int blocks = 256, threads = 256; // Kernel launch configuration
    for (int i = 0; i < baseCount; ++i)
    {
        unsigned int p = base[i];
        unsigned long long pp = (unsigned long long)p * (unsigned long long)p;
        if (pp > N)
            break;

        unsigned int start = (unsigned int)pp;
        mark_kernel<<<blocks, threads>>>(d_isPrime, N, p, start);

        // Check for kernel launch errors
        cudaError_t kerr = cudaGetLastError();
        if (kerr != cudaSuccess)
        {
            fprintf(stderr, "Kernel error for p=%u: %s\n", p, cudaGetErrorString(kerr));
            break;
        }
    }

    // Wait for all kernels to finish
    check("cudaDeviceSynchronize", cudaDeviceSynchronize());

    // Step 5: Stop GPU timing
    cudaEventRecord(evStop);
    cudaEventSynchronize(evStop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, evStart, evStop);

    // Step 6: Copy results back to host
    unsigned char *isPrime = (unsigned char *)malloc((size_t)(N + 1));
    check("cudaMemcpy D2H", cudaMemcpy(isPrime, d_isPrime, (size_t)(N + 1), cudaMemcpyDeviceToHost));

    // Step 7: Count primes and print last 10
    int count = 0;
    for (unsigned int i = 2; i <= N; ++i)
        if (isPrime[i])
            ++count;

    printf("=== CUDA Prime Generator ===\n");
    printf("N = %u\n", N);
    printf("Prime Count        : %d\n", count);
    printf("Last 10 Primes     : ");
    int printed = 0;
    for (int i = (int)N; i >= 2 && printed < 10; --i)
        if (isPrime[i])
        {
            printf("%d ", i);
            ++printed;
        }
    if (printed == 0)
        printf("(none)");
    printf("\nGPU sieve time     : %.3f ms\n", ms);
    printf("===================================\n");

    // Step 8: Cleanup
    free(isPrime);
    free(base);
    cudaFree(d_isPrime);
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    cudaDeviceReset();
    return 0;
}
