package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import java.util.Random;

/**
 * Small numerical helpers shared by recurrent layers.
 * Package-private so model implementations can reuse them without exposing
 * low-level operations as public API.
 */
final class NeuralMath {

    private NeuralMath() {
    }

    static double[] affine(
            double[] input,
            double[] previousHidden,
            double[][] inputWeights,
            double[][] recurrentWeights,
            double[] bias
    ) {
        double[] result = new double[bias.length];

        for (int out = 0; out < result.length; out++) {
            double sum = bias[out];

            for (int in = 0; in < input.length; in++) {
                sum += inputWeights[out][in] * input[in];
            }

            for (int in = 0; in < previousHidden.length; in++) {
                sum += recurrentWeights[out][in] * previousHidden[in];
            }

            result[out] = sum;
        }

        return result;
    }

    static void accumulateAffineGradients(
            double[] preActivationGradients,
            double[] input,
            double[] previousHidden,
            double[][] inputWeights,
            double[][] recurrentWeights,
            double[][] inputWeightGradients,
            double[][] recurrentWeightGradients,
            double[] biasGradients,
            double[] inputGradients,
            double[] previousHiddenGradients
    ) {
        for (int out = 0; out < preActivationGradients.length; out++) {
            double gradient = preActivationGradients[out];
            biasGradients[out] += gradient;

            for (int in = 0; in < input.length; in++) {
                inputWeightGradients[out][in] += gradient * input[in];
                inputGradients[in] += inputWeights[out][in] * gradient;
            }

            for (int in = 0; in < previousHidden.length; in++) {
                recurrentWeightGradients[out][in] += gradient * previousHidden[in];
                previousHiddenGradients[in] += recurrentWeights[out][in] * gradient;
            }
        }
    }

    static double[][] initializeWeights(
            int outputSize,
            int inputSize,
            Random random
    ) {
        double limit = Math.sqrt(6.0 / (inputSize + outputSize));
        double[][] weights = new double[outputSize][inputSize];

        for (int out = 0; out < outputSize; out++) {
            for (int in = 0; in < inputSize; in++) {
                weights[out][in] = (random.nextDouble() * 2.0 - 1.0) * limit;
            }
        }

        return weights;
    }

    static double sigmoid(double value) {
        if (value >= 0.0) {
            return 1.0 / (1.0 + Math.exp(-value));
        }

        double exp = Math.exp(value);
        return exp / (1.0 + exp);
    }

    static double vectorNorm(double[] vector) {
        double sum = 0.0;
        for (double value : vector) {
            sum += value * value;
        }
        return Math.sqrt(sum);
    }

    static double euclideanDistance(double[] a, double[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException("Vector sizes must match");
        }

        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            double difference = a[i] - b[i];
            sum += difference * difference;
        }
        return Math.sqrt(sum);
    }

    static void update(
            double[][] parameters,
            double[][] gradients,
            double learningRate,
            double scale
    ) {
        for (int i = 0; i < parameters.length; i++) {
            update(parameters[i], gradients[i], learningRate, scale);
        }
    }

    static void update(
            double[] parameters,
            double[] gradients,
            double learningRate,
            double scale
    ) {
        for (int i = 0; i < parameters.length; i++) {
            parameters[i] -= learningRate * scale * gradients[i];
        }
    }

    static double squaredNorm(double[][] values) {
        double sum = 0.0;
        for (double[] row : values) {
            sum += squaredNorm(row);
        }
        return sum;
    }

    static double squaredNorm(double[] values) {
        double sum = 0.0;
        for (double value : values) {
            sum += value * value;
        }
        return sum;
    }
}
