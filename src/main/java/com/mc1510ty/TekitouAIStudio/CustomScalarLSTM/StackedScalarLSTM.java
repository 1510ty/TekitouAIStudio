package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import java.util.Objects;

final class StackedScalarLSTM {

    private final int inputSize;
    private final int hiddenSize;
    private final CustomScalarLSTM[] layers;

    StackedScalarLSTM(
            int inputSize,
            int hiddenSize,
            int layerCount,
            long seed
    ) {
        if (inputSize <= 0 || hiddenSize <= 0 || layerCount <= 0) {
            throw new IllegalArgumentException("Dimensions and layerCount must be positive");
        }

        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.layers = new CustomScalarLSTM[layerCount];

        layers[0] = new CustomScalarLSTM(
                inputSize,
                hiddenSize,
                seed
        );

        for (int i = 1; i < layerCount; i++) {
            layers[i] = new CustomScalarLSTM(
                    hiddenSize,
                    hiddenSize,
                    seed + 0x9E3779B97F4A7C15L * i
            );
        }
    }

    State newState() {
        ScalarLSTMState[] states = new ScalarLSTMState[layers.length];

        for (int i = 0; i < layers.length; i++) {
            states[i] = layers[i].newState();
        }

        return new State(this, states);
    }

    double[] forward(double[] input, State state) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(state, "state");
        state.validateOwner(this);

        double[] current = input;

        for (int i = 0; i < layers.length; i++) {
            double[] layerInput = current;

            double[] output = layers[i].forward(
                    layerInput,
                    state.layerStates[i]
            );

            // The first layer changes embeddingSize into hiddenSize.
            // Higher layers use identity residual connections.
            if (i > 0) {
                addResidual(output, layerInput);
            }

            current = output;
        }

        return current;
    }

    TrainingPass forwardSequenceForTraining(
            double[][] inputs,
            State state
    ) {
        Objects.requireNonNull(inputs, "inputs");
        Objects.requireNonNull(state, "state");
        state.validateOwner(this);

        CustomScalarLSTM.TrainingPass[] passes =
                new CustomScalarLSTM.TrainingPass[layers.length];

        double[][] currentInputs = inputs;

        for (int i = 0; i < layers.length; i++) {
            passes[i] = layers[i].forwardSequenceForTraining(
                    currentInputs,
                    state.layerStates[i]
            );

            double[][] outputs = passes[i].getOutputs();

            if (i > 0) {
                addResidual(outputs, currentInputs);
            }

            currentInputs = outputs;
        }

        return new TrainingPass(this, passes, currentInputs);
    }

    Gradients backward(
            TrainingPass pass,
            double[][] outputGradients
    ) {
        Objects.requireNonNull(pass, "pass");
        Objects.requireNonNull(outputGradients, "outputGradients");

        if (pass.owner != this) {
            throw new IllegalArgumentException(
                    "TrainingPass belongs to another model"
            );
        }

        if (outputGradients.length != pass.outputs.length) {
            throw new IllegalArgumentException(
                    "Output gradient sequence length mismatch"
            );
        }

        double[][] currentGradients = copySequence(outputGradients);

        CustomScalarLSTM.Gradients[] layerGradients =
                new CustomScalarLSTM.Gradients[layers.length];

        for (int i = layers.length - 1; i >= 0; i--) {

            // Gradient through the sLSTM transformation.
            layerGradients[i] = layers[i].backward(
                    pass.layerPasses[i],
                    currentGradients
            );

            double[][] inputGradients =
                    layerGradients[i].getInputGradients();

            // Gradient through the identity residual path.
            if (i > 0) {
                addResidual(inputGradients, currentGradients);
            }

            currentGradients = inputGradients;
        }

        return new Gradients(
                this,
                layerGradients,
                currentGradients
        );
    }

    int getLayerCount() {
        return layers.length;
    }

    int getInputSize() {
        return inputSize;
    }

    int getHiddenSize() {
        return hiddenSize;
    }

    double[][][] getParameterMatrices() {
        double[][][] result = new double[layers.length * 8][][];
        int index = 0;

        for (CustomScalarLSTM layer : layers) {
            ScalarLSTMParameters p = layer.parameters;

            result[index++] = p.wZ;
            result[index++] = p.wI;
            result[index++] = p.wF;
            result[index++] = p.wO;

            result[index++] = p.rZ;
            result[index++] = p.rI;
            result[index++] = p.rF;
            result[index++] = p.rO;
        }

        return result;
    }

    double[][] getParameterVectors() {
        double[][] result = new double[layers.length * 4][];
        int index = 0;

        for (CustomScalarLSTM layer : layers) {
            ScalarLSTMParameters p = layer.parameters;

            result[index++] = p.bZ;
            result[index++] = p.bI;
            result[index++] = p.bF;
            result[index++] = p.bO;
        }

        return result;
    }

    private static void addResidual(
            double[] output,
            double[] residual
    ) {
        if (output.length != residual.length) {
            throw new IllegalArgumentException("Residual dimensions do not match");
        }

        for (int i = 0; i < output.length; i++) {
            output[i] += residual[i];
        }
    }

    private static void addResidual(
            double[][] outputs,
            double[][] residuals
    ) {
        if (outputs.length != residuals.length) {
            throw new IllegalArgumentException("Residual sequence lengths do not match");
        }

        for (int t = 0; t < outputs.length; t++) {
            addResidual(outputs[t], residuals[t]);
        }
    }

    private static double[][] copySequence(double[][] source) {
        double[][] copy = new double[source.length][];

        for (int i = 0; i < source.length; i++) {
            if (source[i] == null) {
                throw new IllegalArgumentException(
                        "Output gradient at timestep " + i + " is null"
                );
            }

            copy[i] = source[i].clone();
        }

        return copy;
    }

    static final class State {

        private final StackedScalarLSTM owner;
        private final ScalarLSTMState[] layerStates;

        private State(
                StackedScalarLSTM owner,
                ScalarLSTMState[] layerStates
        ) {
            this.owner = owner;
            this.layerStates = layerStates;
        }

        private void validateOwner(StackedScalarLSTM expectedOwner) {
            if (owner != expectedOwner) {
                throw new IllegalArgumentException(
                        "State belongs to another model"
                );
            }
        }

        public void reset() {
            for (ScalarLSTMState state : layerStates) {
                state.reset();
            }
        }
    }

    static final class TrainingPass {

        private final StackedScalarLSTM owner;
        private final CustomScalarLSTM.TrainingPass[] layerPasses;
        private final double[][] outputs;

        private TrainingPass(
                StackedScalarLSTM owner,
                CustomScalarLSTM.TrainingPass[] layerPasses,
                double[][] outputs
        ) {
            this.owner = owner;
            this.layerPasses = layerPasses;
            this.outputs = outputs;
        }

        double[][] getOutputs() {
            return copySequence(outputs);
        }
    }

    static final class Gradients {

        private final StackedScalarLSTM owner;
        private final CustomScalarLSTM.Gradients[] layerGradients;
        private final double[][] inputGradients;

        private Gradients(
                StackedScalarLSTM owner,
                CustomScalarLSTM.Gradients[] layerGradients,
                double[][] inputGradients
        ) {
            this.owner = owner;
            this.layerGradients = layerGradients;
            this.inputGradients = inputGradients;
        }

        double[][] getInputGradients() {
            return copySequence(inputGradients);
        }

        double gradientNorm() {
            double sum = 0.0;

            for (CustomScalarLSTM.Gradients gradients : layerGradients) {
                double norm = gradients.gradientNorm();
                sum += norm * norm;
            }

            return Math.sqrt(sum);
        }

        double[][][] getWeightGradients() {
            double[][][] result =
                    new double[layerGradients.length * 8][][];

            int index = 0;

            for (CustomScalarLSTM.Gradients g : layerGradients) {
                result[index++] = g.wZ;
                result[index++] = g.wI;
                result[index++] = g.wF;
                result[index++] = g.wO;

                result[index++] = g.rZ;
                result[index++] = g.rI;
                result[index++] = g.rF;
                result[index++] = g.rO;
            }

            return result;
        }

        double[][] getBiasGradients() {
            double[][] result =
                    new double[layerGradients.length * 4][];

            int index = 0;

            for (CustomScalarLSTM.Gradients g : layerGradients) {
                result[index++] = g.bZ;
                result[index++] = g.bI;
                result[index++] = g.bF;
                result[index++] = g.bO;
            }

            return result;
        }
    }
}