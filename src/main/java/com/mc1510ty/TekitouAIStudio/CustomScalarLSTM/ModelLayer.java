package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

public interface ModelLayer {

    int inputSize();

    int outputSize();

    State newState();

    double[] forward(
            double[] input,
            State state
    );

    TrainingPass forwardSequenceForTraining(
            double[][] inputs,
            State state
    );

    Gradients backward(
            TrainingPass pass,
            double[][] outputGradients
    );

    double[][][] getParameterMatrices();

    double[][] getParameterVectors();


    interface State {
        void reset();
    }


    interface TrainingPass {
        double[][] getOutputs();
    }


    interface Gradients {

        double[][] getInputGradients();

        double[][][] getWeightGradients();

        double[][] getBiasGradients();

        double gradientNorm();
    }
}