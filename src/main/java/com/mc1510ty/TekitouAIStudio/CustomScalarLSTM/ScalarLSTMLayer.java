package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import java.util.Objects;

public final class ScalarLSTMLayer implements ModelLayer {

    private final int inputSize;
    private final int hiddenSize;

    private final CustomScalarLSTM layer;

    public ScalarLSTMLayer(
            int inputSize,
            int hiddenSize,
            long seed
    ) {
        if (inputSize <= 0 || hiddenSize <= 0) {
            throw new IllegalArgumentException(
                    "Dimensions must be positive"
            );
        }

        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;

        this.layer = new CustomScalarLSTM(
                inputSize,
                hiddenSize,
                seed
        );
    }

    @Override
    public int inputSize() {
        return inputSize;
    }

    @Override
    public int outputSize() {
        return hiddenSize;
    }

    @Override
    public State newState() {
        return new ScalarState(
                this,
                layer.newState()
        );
    }

    @Override
    public double[] forward(
            double[] input,
            State state
    ) {
        return layer.forward(
                input,
                requireState(state).delegate
        );
    }

    @Override
    public TrainingPass forwardSequenceForTraining(
            double[][] inputs,
            State state
    ) {
        CustomScalarLSTM.TrainingPass pass =
                layer.forwardSequenceForTraining(
                        inputs,
                        requireState(state).delegate
                );

        return new ScalarTrainingPass(this, pass);
    }

    @Override
    public Gradients backward(
            TrainingPass pass,
            double[][] outputGradients
    ) {
        if (!(pass instanceof ScalarTrainingPass scalarPass)
                || scalarPass.owner != this) {
            throw new IllegalArgumentException(
                    "TrainingPass belongs to another layer"
            );
        }

        CustomScalarLSTM.Gradients gradients =
                layer.backward(
                        scalarPass.delegate,
                        outputGradients
                );

        return new ScalarGradients(gradients);
    }

    @Override
    public double[][][] getParameterMatrices() {
        ScalarLSTMParameters p = layer.parameters;

        return new double[][][]{
                p.wZ,
                p.wI,
                p.wF,
                p.wO,

                p.rZ,
                p.rI,
                p.rF,
                p.rO
        };
    }

    @Override
    public double[][] getParameterVectors() {
        ScalarLSTMParameters p = layer.parameters;

        return new double[][]{
                p.bZ,
                p.bI,
                p.bF,
                p.bO
        };
    }

    private ScalarState requireState(State state) {
        if (!(state instanceof ScalarState scalarState)
                || scalarState.owner != this) {
            throw new IllegalArgumentException(
                    "State belongs to another layer"
            );
        }

        return scalarState;
    }


    private static final class ScalarState implements State {

        private final ScalarLSTMLayer owner;
        private final ScalarLSTMState delegate;

        private ScalarState(
                ScalarLSTMLayer owner,
                ScalarLSTMState delegate
        ) {
            this.owner = owner;
            this.delegate = delegate;
        }

        @Override
        public void reset() {
            delegate.reset();
        }
    }


    private static final class ScalarTrainingPass
            implements TrainingPass {

        private final ScalarLSTMLayer owner;
        private final CustomScalarLSTM.TrainingPass delegate;

        private ScalarTrainingPass(
                ScalarLSTMLayer owner,
                CustomScalarLSTM.TrainingPass delegate
        ) {
            this.owner = owner;
            this.delegate = delegate;
        }

        @Override
        public double[][] getOutputs() {
            return delegate.getOutputs();
        }
    }


    private static final class ScalarGradients
            implements Gradients {

        private final CustomScalarLSTM.Gradients delegate;

        private ScalarGradients(
                CustomScalarLSTM.Gradients delegate
        ) {
            this.delegate = delegate;
        }

        @Override
        public double[][] getInputGradients() {
            return delegate.getInputGradients();
        }

        @Override
        public double[][][] getWeightGradients() {
            return new double[][][]{
                    delegate.wZ,
                    delegate.wI,
                    delegate.wF,
                    delegate.wO,

                    delegate.rZ,
                    delegate.rI,
                    delegate.rF,
                    delegate.rO
            };
        }

        @Override
        public double[][] getBiasGradients() {
            return new double[][]{
                    delegate.bZ,
                    delegate.bI,
                    delegate.bF,
                    delegate.bO
            };
        }

        @Override
        public double gradientNorm() {
            return delegate.gradientNorm();
        }
    }
}