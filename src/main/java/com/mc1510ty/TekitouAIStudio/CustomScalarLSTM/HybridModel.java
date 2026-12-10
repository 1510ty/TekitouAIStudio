package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

public final class HybridModel {

    private final List<ModelLayer> layers;
    private final boolean[] residualEnabled;

    private final int inputSize;
    private final int outputSize;

    public HybridModel(List<ModelLayer> layers) {

        Objects.requireNonNull(layers, "layers");

        if (layers.isEmpty()) {
            throw new IllegalArgumentException(
                    "At least one layer is required"
            );
        }

        this.layers = List.copyOf(layers);
        this.residualEnabled = new boolean[layers.size()];

        for (int i = 0; i < layers.size(); i++) {

            ModelLayer layer = Objects.requireNonNull(
                    layers.get(i),
                    "layer " + i
            );

            if (i > 0) {
                ModelLayer previous = layers.get(i - 1);

                if (previous.outputSize() != layer.inputSize()) {
                    throw new IllegalArgumentException(
                            "Layer dimension mismatch at layer " + (i + 1)
                    );
                }

                // 入出力次元が一致する層にはResidualを適用
                residualEnabled[i] =
                        layer.inputSize() == layer.outputSize();
            }
        }

        this.inputSize = layers.getFirst().inputSize();
        this.outputSize = layers.getLast().outputSize();
    }

    public int getInputSize() {
        return inputSize;
    }

    public int getOutputSize() {
        return outputSize;
    }

    public int getLayerCount() {
        return layers.size();
    }

    public List<ModelLayer> getLayers() {
        return layers;
    }

    public State newState() {

        ModelLayer.State[] states =
                new ModelLayer.State[layers.size()];

        for (int i = 0; i < layers.size(); i++) {
            states[i] = layers.get(i).newState();
        }

        return new State(this, states);
    }

    public double[] forward(
            double[] input,
            State state
    ) {
        Objects.requireNonNull(input, "input");
        validateState(state);

        if (input.length != inputSize) {
            throw new IllegalArgumentException(
                    "Input dimension mismatch"
            );
        }

        double[] current = input;

        for (int i = 0; i < layers.size(); i++) {

            ModelLayer layer = layers.get(i);

            double[] layerInput = current;

            double[] output = layer.forward(
                    layerInput,
                    state.layerStates[i]
            );

            if (output.length != layer.outputSize()) {
                throw new IllegalStateException(
                        "Layer " + (i + 1) + " returned invalid output size"
                );
            }

            if (residualEnabled[i]) {
                addResidual(output, layerInput);
            }

            current = output;
        }

        return current;
    }

    public TrainingPass forwardSequenceForTraining(
            double[][] inputs,
            State state
    ) {
        Objects.requireNonNull(inputs, "inputs");
        validateState(state);

        double[][] currentInputs = inputs;

        ModelLayer.TrainingPass[] passes =
                new ModelLayer.TrainingPass[layers.size()];

        for (int i = 0; i < layers.size(); i++) {

            ModelLayer layer = layers.get(i);

            double[][] layerInputs = currentInputs;

            passes[i] = layer.forwardSequenceForTraining(
                    layerInputs,
                    state.layerStates[i]
            );

            double[][] outputs = passes[i].getOutputs();

            if (outputs.length != inputs.length) {
                throw new IllegalStateException(
                        "Layer " + (i + 1)
                                + " returned invalid sequence length"
                );
            }

            if (residualEnabled[i]) {
                addResidual(outputs, layerInputs);
            }

            currentInputs = outputs;
        }

        return new TrainingPass(
                this,
                passes,
                currentInputs
        );
    }

    public Gradients backward(
            TrainingPass pass,
            double[][] outputGradients
    ) {
        Objects.requireNonNull(pass, "pass");
        Objects.requireNonNull(
                outputGradients,
                "outputGradients"
        );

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

        double[][] currentGradients =
                copySequence(outputGradients);

        ModelLayer.Gradients[] layerGradients =
                new ModelLayer.Gradients[layers.size()];

        for (int i = layers.size() - 1; i >= 0; i--) {

            ModelLayer layer = layers.get(i);

            layerGradients[i] = layer.backward(
                    pass.layerPasses[i],
                    currentGradients
            );

            double[][] inputGradients =
                    layerGradients[i].getInputGradients();

            if (inputGradients.length != currentGradients.length) {
                throw new IllegalStateException(
                        "Layer " + (i + 1)
                                + " returned invalid input gradients"
                );
            }

            // Residual経路の勾配を加算
            if (residualEnabled[i]) {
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

    public double[][][] getParameterMatrices() {

        List<double[][]> result = new ArrayList<>();

        for (ModelLayer layer : layers) {
            for (double[][] matrix : layer.getParameterMatrices()) {
                result.add(matrix);
            }
        }

        return result.toArray(new double[0][][]);
    }

    public double[][] getParameterVectors() {

        List<double[]> result = new ArrayList<>();

        for (ModelLayer layer : layers) {
            for (double[] vector : layer.getParameterVectors()) {
                result.add(vector);
            }
        }

        return result.toArray(new double[0][]);
    }

    private void validateState(State state) {

        Objects.requireNonNull(state, "state");

        if (state.owner != this) {
            throw new IllegalArgumentException(
                    "State belongs to another model"
            );
        }
    }

    private static void addResidual(
            double[] output,
            double[] residual
    ) {
        if (output.length != residual.length) {
            throw new IllegalArgumentException(
                    "Residual dimensions do not match"
            );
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
            throw new IllegalArgumentException(
                    "Residual sequence lengths do not match"
            );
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
                        "Null gradient at timestep " + i
                );
            }

            copy[i] = source[i].clone();
        }

        return copy;
    }


    public static final class State {

        private final HybridModel owner;
        private final ModelLayer.State[] layerStates;

        private State(
                HybridModel owner,
                ModelLayer.State[] layerStates
        ) {
            this.owner = owner;
            this.layerStates = layerStates;
        }

        public void reset() {
            for (ModelLayer.State state : layerStates) {
                state.reset();
            }
        }
    }


    public static final class TrainingPass {

        private final HybridModel owner;
        private final ModelLayer.TrainingPass[] layerPasses;
        private final double[][] outputs;

        private TrainingPass(
                HybridModel owner,
                ModelLayer.TrainingPass[] layerPasses,
                double[][] outputs
        ) {
            this.owner = owner;
            this.layerPasses = layerPasses;
            this.outputs = outputs;
        }

        public double[][] getOutputs() {
            return copySequence(outputs);
        }
    }


    public static final class Gradients {

        private final HybridModel owner;
        private final ModelLayer.Gradients[] layerGradients;
        private final double[][] inputGradients;

        private Gradients(
                HybridModel owner,
                ModelLayer.Gradients[] layerGradients,
                double[][] inputGradients
        ) {
            this.owner = owner;
            this.layerGradients = layerGradients;
            this.inputGradients = inputGradients;
        }

        public double[][] getInputGradients() {
            return copySequence(inputGradients);
        }

        public double gradientNorm() {

            double sum = 0.0;

            for (ModelLayer.Gradients gradients : layerGradients) {
                double norm = gradients.gradientNorm();
                sum += norm * norm;
            }

            return Math.sqrt(sum);
        }

        public double[][][] getWeightGradients() {

            List<double[][]> result = new ArrayList<>();

            for (ModelLayer.Gradients gradients : layerGradients) {
                for (double[][] matrix : gradients.getWeightGradients()) {
                    result.add(matrix);
                }
            }

            return result.toArray(new double[0][][]);
        }

        public double[][] getBiasGradients() {

            List<double[]> result = new ArrayList<>();

            for (ModelLayer.Gradients gradients : layerGradients) {
                for (double[] vector : gradients.getBiasGradients()) {
                    result.add(vector);
                }
            }

            return result.toArray(new double[0][]);
        }
    }
}