package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import java.util.Random;

/** Trainable parameters of one sLSTM layer. */
final class ScalarLSTMParameters {

    final double[][] wZ;
    final double[][] wI;
    final double[][] wF;
    final double[][] wO;

    final double[][] rZ;
    final double[][] rI;
    final double[][] rF;
    final double[][] rO;

    final double[] bZ;
    final double[] bI;
    final double[] bF;
    final double[] bO;

    ScalarLSTMParameters(int inputSize, int hiddenSize, long seed) {
        Random random = new Random(seed);

        wZ = NeuralMath.initializeWeights(hiddenSize, inputSize, random);
        wI = NeuralMath.initializeWeights(hiddenSize, inputSize, random);
        wF = NeuralMath.initializeWeights(hiddenSize, inputSize, random);
        wO = NeuralMath.initializeWeights(hiddenSize, inputSize, random);

        rZ = NeuralMath.initializeWeights(hiddenSize, hiddenSize, random);
        rI = NeuralMath.initializeWeights(hiddenSize, hiddenSize, random);
        rF = NeuralMath.initializeWeights(hiddenSize, hiddenSize, random);
        rO = NeuralMath.initializeWeights(hiddenSize, hiddenSize, random);

        bZ = new double[hiddenSize];
        bI = new double[hiddenSize];
        bF = new double[hiddenSize];
        bO = new double[hiddenSize];
    }
}
