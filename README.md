# CUDA Random Forest

This project implements a Random Forest algorithm using CUDA for parallelization. The implementation allows for efficient training and prediction processes by leveraging the computational power of GPUs.

## Requirements

- CUDA Toolkit (version X.X or higher)
- CMake (version X.X or higher)
- A compatible NVIDIA GPU

## Building the Project

1. Clone the repository:
   ```
   git clone <repository-url>
   cd cuda-random-forest
   ```

2. Create a build directory:
   ```
   mkdir build
   cd build
   ```

3. Run CMake to configure the project:
   ```
   cmake ..
   ```

4. Build the project:
   ```
   make
   ```

## Running the Project

After building the project, you can run the CUDA Random Forest implementation. Ensure you have your dataset ready and modify the source code as necessary to load your data.

## Usage

The main functionalities of the Random Forest implementation include:

- **Fitting the Model**: Use the `fit` method to train the Random Forest model on your dataset.
- **Predicting Outcomes**: Use the `predict` method to make predictions on new data.

## Example

Refer to the source code in `src/RandomForest.cu` for examples of how to use the Random Forest class.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.