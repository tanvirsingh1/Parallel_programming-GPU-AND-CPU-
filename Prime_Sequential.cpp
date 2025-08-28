/*
 * Sequential Prime Number Generator (Sieve of Eratosthenes)
 * ---------------------------------------------------------
 * This program generates all prime numbers up to a user-specified limit N
 * using the classic Sieve of Eratosthenes algorithm in a sequential manner.
 *
 * How it works:
 *  - Allocates a byte array where each index represents whether a number is prime.
 *  - Initializes all numbers as prime except 0 and 1.
 *  - Iteratively marks multiples of each prime as composite.
 *  - Counts how many primes remain and prints the last 10 primes found.
 * This version serves as the baseline for comparing parallel implementations
 * using OpenMP, MPI, and CUDA.
 *
 * Author(s): Gazal Garg, Tanvir Singh
 * Date: 15th August 2025
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// Helper function to print a formatted timing report
static void reportTime(const char *msg, double span)
{
    printf("%-20s : %8.3f ms\n", msg, span * 1000.0);
}

// Sequential Sieve of Eratosthenes
// Marks non-prime numbers and returns the count of primes <= N
static int sieve_seq(unsigned int N, unsigned char *isPrime)
{
    if (N < 2)
        return 0;

    // Initialize all numbers as prime
    for (unsigned int i = 0; i <= N; ++i)
        isPrime[i] = 1;

    // 0 and 1 are not prime
    isPrime[0] = isPrime[1] = 0;

    // Only need to check up to sqrt(N)
    unsigned int r = (unsigned int)floor(sqrt((double)N));
    for (unsigned int p = 2; p <= r; ++p)
    {
        if (isPrime[p])
        {
            // Start marking multiples from p^2
            unsigned int start = p * p;
            for (unsigned int m = start; m <= N; m += p)
                isPrime[m] = 0;
        }
    }

    // Count how many primes remain
    int cnt = 0;
    for (unsigned int i = 2; i <= N; ++i)
        if (isPrime[i])
            ++cnt;

    return cnt;
}

int main(int argc, char **argv)
{
    // Expect exactly one command-line argument (N)
    if (argc != 2)
    {
        fprintf(stderr, "Usage: %s N\n", argv[0]);
        return 1;
    }
    unsigned int N = (unsigned int)strtoul(argv[1], NULL, 10);

    printf("=== Sequential Prime Generator ===\n");
    printf("N = %u\n", N);

    // Measure allocation time
    clock_t t0 = clock();
    unsigned char *isPrime = (unsigned char *)malloc((size_t)(N + 1));
    if (!isPrime)
    {
        fprintf(stderr, "malloc failed\n");
        return 2;
    }
    clock_t t1 = clock();
    reportTime("Allocation", (double)(t1 - t0) / CLOCKS_PER_SEC);

    // Run the sieve and measure time
    clock_t t2 = clock();
    int count = sieve_seq(N, isPrime);
    clock_t t3 = clock();
    reportTime("Sieve (Seq)", (double)(t3 - t2) / CLOCKS_PER_SEC);

    // Print last 10 primes found
    printf("Prime Count        : %d\n", count);
    printf("Last 10 Primes     : ");
    int printed = 0;
    for (int i = (int)N; i >= 2 && printed < 10; --i)
    {
        if (isPrime[i])
        {
            printf("%d ", i);
            ++printed;
        }
    }
    printf("\n");

    // Free memory and measure time
    clock_t t4 = clock();
    free(isPrime);
    clock_t t5 = clock();
    reportTime("Deallocation", (double)(t5 - t4) / CLOCKS_PER_SEC);

    printf("===================================\n");

    return 0;
}