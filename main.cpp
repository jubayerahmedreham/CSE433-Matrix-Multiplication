#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <omp.h>
#include <filesystem>
#include <cerrno>

using namespace std;
using namespace chrono;
namespace fs = std::filesystem;

using Matrix = vector<double>;

const int REPEAT_COUNT = 5;

const vector<int> MATRIX_SIZES = {
    128, 256, 512, 1024
};

const vector<int> POSSIBLE_THREADS = {
    1, 2, 4, 8
};

void initializeMatrix(Matrix &A, int n, int seed)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            A[i * n + j] =
                ((i * 7 + j * 3 + seed) % 100) / 10.0;
        }
    }
}

void sequentialMultiply(
    const Matrix &A,
    const Matrix &B,
    Matrix &C,
    int n)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            double sum = 0.0;

            for (int k = 0; k < n; k++)
            {
                sum += A[i * n + k] *
                       B[k * n + j];
            }

            C[i * n + j] = sum;
        }
    }
}

void parallelMultiply(
    const Matrix &A,
    const Matrix &B,
    Matrix &C,
    int n,
    int numThreads)
{
    #pragma omp parallel for num_threads(numThreads) schedule(static)

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            double sum = 0.0;

            for (int k = 0; k < n; k++)
            {
                sum += A[i * n + k] *
                       B[k * n + j];
            }

            C[i * n + j] = sum;
        }
    }
}

bool validateResults(
    const Matrix &A,
    const Matrix &B,
    int n)
{
    const double tolerance = 1e-9;

    for (int i = 0; i < n * n; i++)
    {
        if (fabs(A[i] - B[i]) >
            tolerance * max(1.0, fabs(A[i])))
        {
            return false;
        }
    }

    return true;
}

double calculateChecksum(const Matrix &C)
{
    double checksum = 0.0;

    for (double value : C)
    {
        checksum += value;
    }

    return checksum;
}

template <typename Function>
double measureAverageTime(Function function)
{
    double totalTime = 0.0;

    function();

    
    for (int run = 0; run < REPEAT_COUNT; run++)
    {
        auto start = steady_clock::now();

        function();

        auto end = steady_clock::now();

        duration<double, milli> elapsed = end - start;

        totalTime += elapsed.count();
    }

    return totalTime / REPEAT_COUNT;
}

int main()
{
  
    omp_set_dynamic(0);

    cout << "============================================\n";
    cout << " SEQUENTIAL VS OPENMP MATRIX MULTIPLICATION\n";
    cout << "============================================\n\n";

    int availableProcessors = omp_get_num_procs();

    int maximumThreads = omp_get_max_threads();

    int availableThreads = min(
        availableProcessors,
        maximumThreads
    );

    cout << "Available Logical Processors: "
         << availableProcessors << "\n";

    cout << "Maximum OpenMP Threads: "
         << maximumThreads << "\n";

    cout << "Threads Used in Experiments: ";

    vector<int> threadCounts;

    for (int t : POSSIBLE_THREADS)
    {
        if (t <= availableThreads)
        {
            threadCounts.push_back(t);
            cout << t << " ";
        }
    }

    if (threadCounts.empty())
    {
        threadCounts.push_back(1);
        cout << "1";
    }

    cout << "\nRepeated Runs: "
         << REPEAT_COUNT << "\n\n";

    fs::create_directories("results");

    ofstream file("results/openmp_results.csv",
                   ios::out | ios::trunc);

    if (!file.is_open())
    {
        cerr << "CSV Error: "
             <<  strerror(errno) << '\n';
        return 1;
    }

    file << "Matrix_Size,Method,Threads,"
         << "Execution_Time_ms,Speedup,"
         << "Parallel_Efficiency_Percent,Validation\n";

    cout << fixed << setprecision(4);

    for (int n : MATRIX_SIZES)
    {
        cout << "\n============================================\n";
        cout << "Matrix Size: " << n << " x " << n << "\n";
        cout << "============================================\n";

        Matrix A(n * n);
        Matrix B(n * n);

        Matrix sequentialResult(n * n);
        Matrix parallelResult(n * n);

        initializeMatrix(A, n, 10);
        initializeMatrix(B, n, 20);

        double sequentialTime = measureAverageTime([&]()
        {
            sequentialMultiply(
                A, B, sequentialResult, n
            );
        });

        cout << "\nSequential Execution Time: "
             << sequentialTime << " ms\n";

        file << n << ",Sequential,1,"
             << sequentialTime
             << ",1.0,100.0,Passed\n";

        cout << "\nOPENMP RESULTS:\n\n";

        cout << left
             << setw(12) << "Threads"
             << setw(18) << "Time (ms)"
             << setw(15) << "Speedup"
             << setw(18) << "Efficiency (%)"
             << "Validation\n";

        for (int threads : threadCounts)
        {

            double parallelTime = measureAverageTime([&]()
            {
                parallelMultiply(
                    A, B, parallelResult, n, threads
                );
            });

       
            bool valid = validateResults(
                sequentialResult,
                parallelResult,
                n
            );

            
            double speedup =
                sequentialTime / parallelTime;

            
            double efficiency =
                (speedup / threads) * 100.0;

            
            cout << left
                 << setw(12) << threads
                 << setw(18) << parallelTime
                 << setw(15) << speedup
                 << setw(18) << efficiency
                 << (valid ? "Passed" : "Failed")
                 << "\n";

            
            file << n << ",OpenMP,"
                 << threads << ","
                 << parallelTime << ","
                 << speedup << ","
                 << efficiency << ","
                 << (valid ? "Passed" : "Failed")
                 << "\n";

            if (!valid)
            {
                cout << "WARNING: Validation failed!\n";
            }
        }

        cout << "\nMatrix Checksum: "
             << calculateChecksum(sequentialResult)
             << "\n";
    }

    file.close();

    cout << "\n============================================\n";
    cout << " EXPERIMENT COMPLETED SUCCESSFULLY\n";
    cout << " Results saved in results/openmp_results.csv\n";
    cout << "============================================\n";

    return 0;
}