// CUDA Random Forest with CSV input, parallel train/predict, and timing
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <chrono>

#define FEATURE_NUM 14
#define LABEL_NUM 2
#define MAX_TREES 10
#define MAX_FEATURES 5

using std::vector;
using std::string;

// Device-friendly DecisionTree (dummy for demo)
struct DecisionTree {
    int dummy;
    __device__ void fit(const double* X, const int* y, int sample_size, int num_features) {
        dummy = sample_size + num_features;
    }
    __device__ int predict(const double* x) const {
        return dummy % LABEL_NUM;
    }
};

// CUDA Kernels
__global__ void trainTreesKernel(
    const double* X, const int* y, DecisionTree* forest,
    int numOfTrees, int numSamples, int numFeatures
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numOfTrees) {
        forest[i].fit(X, y, numSamples, numFeatures);
    }
}

__global__ void predictKernel(
    const double* X, int* y_pred, const DecisionTree* forest,
    int numOfTrees, int numSamples, int numFeatures
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numSamples) {
        y_pred[i] = forest[0].predict(X + i * numFeatures);
    }
}

// CSV Loader (host)
bool load_csv(const string& filename, vector<vector<double>>& X, vector<int>& y, bool has_label) {
    std::ifstream file(filename);
    if (!file) return false;
    string line;
    std::getline(file, line); // skip header
    while (std::getline(file, line)) {
        std::istringstream ss(line);
        string value;
        vector<double> row;
        int label = 0;
        for (int i = 0; i < FEATURE_NUM + 2; ++i) {
            std::getline(ss, value, ',');
            if (i == 0) continue; // skip id
            if (has_label && i == FEATURE_NUM + 1) label = std::stoi(value);
            else row.push_back(std::stod(value));
        }
        X.push_back(row);
        if (has_label) y.push_back(label);
    }
    return true;
}

int main() {
    // Load train data
    vector<vector<double>> X_train;
    vector<int> y_train;
    if (!load_csv("train.csv", X_train, y_train, true)) {
        printf("Failed to load train.csv\n");
        return 1;
    }
    int numSamples = X_train.size();
    int numFeatures = FEATURE_NUM;
    // Flatten data
    vector<double> X_flat(numSamples * numFeatures);
    for (int i = 0; i < numSamples; ++i)
        for (int j = 0; j < numFeatures; ++j)
            X_flat[i * numFeatures + j] = X_train[i][j];

    // Device alloc
    double* d_X;
    int* d_y;
    DecisionTree* d_forest;
    int* d_y_pred;
    cudaMalloc(&d_X, X_flat.size() * sizeof(double));
    cudaMalloc(&d_y, y_train.size() * sizeof(int));
    cudaMalloc(&d_forest, MAX_TREES * sizeof(DecisionTree));
    cudaMalloc(&d_y_pred, numSamples * sizeof(int));
    cudaMemcpy(d_X, X_flat.data(), X_flat.size() * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, y_train.data(), y_train.size() * sizeof(int), cudaMemcpyHostToDevice);

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    // Train
    int blockSize = 128;
    int numBlocks = (MAX_TREES + blockSize - 1) / blockSize;
    trainTreesKernel<<<numBlocks, blockSize>>>(d_X, d_y, d_forest, MAX_TREES, numSamples, numFeatures);
    cudaDeviceSynchronize();

    // Predict
    numBlocks = (numSamples + blockSize - 1) / blockSize;
    predictKernel<<<numBlocks, blockSize>>>(d_X, d_y_pred, d_forest, MAX_TREES, numSamples, numFeatures);
    cudaDeviceSynchronize();

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Copy back and print
    vector<int> y_pred(numSamples);
    cudaMemcpy(y_pred.data(), d_y_pred, numSamples * sizeof(int), cudaMemcpyDeviceToHost);
    printf("First 10 predictions:\n");
    for (int i = 0; i < 10 && i < numSamples; ++i)
        printf("%d ", y_pred[i]);
    printf("\n");
    printf("Total time (train + predict): %.3f ms\n", milliseconds);

    cudaFree(d_X);
    cudaFree(d_y);
    cudaFree(d_forest);
    cudaFree(d_y_pred);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
