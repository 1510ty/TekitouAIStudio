package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import java.util.Objects;

/**
 * A small sLSTM implementation with sequence-level backpropagation through time.
 * This implementation is intended for correctness experiments, not optimized CPU execution.
 */
public final class CustomScalarLSTM {

    private static final double EPSILON = 1.0e-12;

        final int inputSize;
        final int hiddenSize;
        final ScalarLSTMParameters parameters;

    public CustomScalarLSTM() {
        this(16, 32, 1510L);
    }

    public CustomScalarLSTM(int inputSize, int hiddenSize, long seed) {
        if (inputSize <= 0 || hiddenSize <= 0) {
            throw new IllegalArgumentException("Dimensions must be positive");
        }

        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.parameters = new ScalarLSTMParameters(inputSize, hiddenSize, seed);
    }

    public State newState() {
        return new State(hiddenSize);
    }

    public double[] forward(double[] input, ScalarLSTMState state) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(state, "state");
        state.validateSize(hiddenSize);
        return forwardStep(input, state).output.clone();
    }

    public double[][] forwardSequence(double[][] inputs, ScalarLSTMState state) {
        return forwardSequenceForTraining(inputs, state).getOutputs();
    }

    /** Runs a sequence and retains the intermediates required by BPTT. */
    public TrainingPass forwardSequenceForTraining(
            double[][] inputs,
            ScalarLSTMState state
    ) {
        Objects.requireNonNull(inputs, "inputs");
        Objects.requireNonNull(state, "state");
        state.validateSize(hiddenSize);

        double[][] outputs = new double[inputs.length][];
        StepCache[] caches = new StepCache[inputs.length];

        for (int t = 0; t < inputs.length; t++) {
            Objects.requireNonNull(inputs[t], "inputs[" + t + "]");
            StepResult result = forwardStep(inputs[t], state);
            outputs[t] = result.output.clone();
            caches[t] = result.cache;
        }

        return new TrainingPass(this, outputs, caches);
    }

    private StepResult forwardStep(double[] input, ScalarLSTMState state) {
        if (input.length != inputSize) {
            throw new IllegalArgumentException(
                    "Expected input size " + inputSize + ", got " + input.length
            );
        }

        ScalarLSTMParameters p = parameters;

        double[] hPrev = state.hidden.clone();
        double[] cPrev = state.cell.clone();
        double[] nPrev = state.normalizer.clone();
        double[] mPrev = state.stabilizer.clone();

        double[] zPre = NeuralMath.affine(input, hPrev, p.wZ, p.rZ, p.bZ);
        double[] iPre = NeuralMath.affine(input, hPrev, p.wI, p.rI, p.bI);
        double[] fPre = NeuralMath.affine(input, hPrev, p.wF, p.rF, p.bF);
        double[] oPre = NeuralMath.affine(input, hPrev, p.wO, p.rO, p.bO);

        double[] z = new double[hiddenSize];
        double[] inputGate = new double[hiddenSize];
        double[] forgetGate = new double[hiddenSize];
        double[] outputGate = new double[hiddenSize];
        double[] pValues = new double[hiddenSize];
        double[] qValues = iPre.clone();

        for (int j = 0; j < hiddenSize; j++) {
            double pValue = fPre[j] + mPrev[j];
            double currentM = Math.max(pValue, qValues[j]);

            pValues[j] = pValue;
            inputGate[j] = Math.exp(qValues[j] - currentM);
            forgetGate[j] = Math.exp(pValue - currentM);
            outputGate[j] = NeuralMath.sigmoid(oPre[j]);
            z[j] = Math.tanh(zPre[j]);

            state.stabilizer[j] = currentM;
            state.cell[j] = forgetGate[j] * cPrev[j]
                    + inputGate[j] * z[j];
            state.normalizer[j] = forgetGate[j] * nPrev[j]
                    + inputGate[j];
            state.hidden[j] = outputGate[j] * state.cell[j]
                    / Math.max(state.normalizer[j], EPSILON);
        }

        StepCache cache = new StepCache(
                input.clone(), hPrev, cPrev, nPrev, mPrev,
                z, inputGate, forgetGate, outputGate,
                state.cell.clone(), state.normalizer.clone(),
                pValues, qValues
        );

        return new StepResult(state.hidden.clone(), cache);
    }

    public Gradients backward(TrainingPass pass, double[][] outputGradients) {
        return ScalarLSTMTraining.backward(this, pass, outputGradients);
    }

    public void applyGradients(
            Gradients gradients,
            double learningRate,
            double maxGradientNorm
    ) {
        ScalarLSTMTraining.applyGradients(
                this, gradients, learningRate, maxGradientNorm
        );
    }

    public double trainMSE(
            double[][] inputs,
            double[][] targets,
            double learningRate
    ) {
        return ScalarLSTMTraining.trainMSE(this, inputs, targets, learningRate);
    }

    public int getInputSize() {
        return inputSize;
    }

    public int getHiddenSize() {
        return hiddenSize;
    }

    public void run() {
        testForward();
        testMemoryMixing();
        testBackwardGradient();
    }

    private void testForward() {
        ScalarLSTMState state = newState();
        System.out.println("=== Custom sLSTM Forward Test ===");
        System.out.println("Input Size: " + inputSize);
        System.out.println("Hidden Size: " + hiddenSize);

        for (int t = 0; t < 8; t++) {
            double[] input = createTestInput(t);
            double[] output = forward(input, state);
            double norm = NeuralMath.vectorNorm(output);

            if (!Double.isFinite(norm)) {
                throw new IllegalStateException(
                        "Non-finite hidden state at step " + t
                );
            }

            System.out.printf(
                    "Step %02d | Norm: %.6f | h[0]: %.6f%n",
                    t, norm, output[0]
            );
        }
    }

    private void testMemoryMixing() {
        double[] inputA = new double[inputSize];
        double[] inputB = new double[inputSize];
        inputA[0] = 1.0;
        inputA[3 % inputSize] = 0.5;
        inputB[1 % inputSize] = 1.0;
        inputB[5 % inputSize] = 0.5;

        ScalarLSTMState freshState = newState();
        double[] baseline = forward(inputB, freshState);

        ScalarLSTMState historyState = newState();
        forward(inputA, historyState);
        double[] conditioned = forward(inputB, historyState);

        double difference = NeuralMath.euclideanDistance(baseline, conditioned);
        historyState.reset();
        double[] resetOutput = forward(inputB, historyState);
        double resetDifference = NeuralMath.euclideanDistance(baseline, resetOutput);

        System.out.println();
        System.out.println("=== Memory Mixing Test ===");
        System.out.printf("History Difference: %.10f%n", difference);
        System.out.printf("Reset Difference: %.10f%n", resetDifference);

        if (difference <= 1.0e-12 || resetDifference > 1.0e-12) {
            throw new IllegalStateException("Memory Mixing test failed");
        }

        System.out.println("Memory Mixing Test Completed.");
    }

    private void testBackwardGradient() {
        double[][] inputs = new double[5][inputSize];
        for (int t = 0; t < inputs.length; t++) {
            inputs[t] = createTestInput(t);
        }

        TrainingPass pass = forwardSequenceForTraining(inputs, newState());
        double[][] outputs = pass.outputs;
        double[][] outputGradients = new double[outputs.length][hiddenSize];
        double denominator = (double) outputs.length * hiddenSize;

        for (int t = 0; t < outputs.length; t++) {
            for (int j = 0; j < hiddenSize; j++) {
                outputGradients[t][j] = outputs[t][j] / denominator;
            }
        }

        Gradients gradients = backward(pass, outputGradients);
        double analytic = gradients.wZ[0][0];

        double original = parameters.wZ[0][0];
        double epsilon = 1.0e-6;
        parameters.wZ[0][0] = original + epsilon;
        double lossPlus = quadraticOutputLoss(inputs);
        parameters.wZ[0][0] = original - epsilon;
        double lossMinus = quadraticOutputLoss(inputs);
        parameters.wZ[0][0] = original;

        double numerical = (lossPlus - lossMinus) / (2.0 * epsilon);
        double absoluteDifference = Math.abs(analytic - numerical);
        double relativeDifference = absoluteDifference
                / Math.max(1.0e-8, Math.abs(analytic) + Math.abs(numerical));

        System.out.println();
        System.out.println("=== BPTT Gradient Test ===");
        System.out.printf("Gradient Norm: %.10f%n", gradients.gradientNorm());
        System.out.printf("Analytic Gradient: %.12e%n", analytic);
        System.out.printf("Numerical Gradient: %.12e%n", numerical);
        System.out.printf("Relative Difference: %.12e%n", relativeDifference);

        if (!Double.isFinite(gradients.gradientNorm())
                || !Double.isFinite(relativeDifference)
                || relativeDifference > 1.0e-3) {
            throw new IllegalStateException("BPTT gradient test failed");
        }

        System.out.println("BPTT Gradient Test Completed.");
    }

    private double quadraticOutputLoss(double[][] inputs) {
        double[][] outputs = forwardSequence(inputs, newState());
        double loss = 0.0;
        double denominator = (double) outputs.length * hiddenSize;

        for (double[] output : outputs) {
            for (double value : output) {
                loss += 0.5 * value * value / denominator;
            }
        }

        return loss;
    }

    private double[] createTestInput(int step) {
        double[] input = new double[inputSize];
        input[step % inputSize] = 1.0;
        input[(step + 3) % inputSize] += 0.5;
        return input;
    }

    /**
     * Compatibility name retained for code that used CustomScalarLSTM.State.
     * The actual state implementation lives in ScalarLSTMState.
     */
    public static final class State extends ScalarLSTMState {
        private State(int hiddenSize) {
            super(hiddenSize);
        }
    }

    public static final class TrainingPass {
        final CustomScalarLSTM owner;
        final double[][] outputs;
        final StepCache[] caches;

        TrainingPass(
                CustomScalarLSTM owner,
                double[][] outputs,
                StepCache[] caches
        ) {
            this.owner = owner;
            this.outputs = outputs;
            this.caches = caches;
        }

        public double[][] getOutputs() {
            double[][] copy = new double[outputs.length][];
            for (int i = 0; i < outputs.length; i++) {
                copy[i] = outputs[i].clone();
            }
            return copy;
        }
    }

    public static final class Gradients {
        final CustomScalarLSTM owner;
        final double[][] inputGradients;

        final double[][] wZ, wI, wF, wO;
        final double[][] rZ, rI, rF, rO;
        final double[] bZ, bI, bF, bO;

        Gradients(CustomScalarLSTM owner, int sequenceLength,
                  int inputSize, int hiddenSize) {
            this.owner = owner;
            inputGradients = new double[sequenceLength][inputSize];
            wZ = new double[hiddenSize][inputSize];
            wI = new double[hiddenSize][inputSize];
            wF = new double[hiddenSize][inputSize];
            wO = new double[hiddenSize][inputSize];
            rZ = new double[hiddenSize][hiddenSize];
            rI = new double[hiddenSize][hiddenSize];
            rF = new double[hiddenSize][hiddenSize];
            rO = new double[hiddenSize][hiddenSize];
            bZ = new double[hiddenSize];
            bI = new double[hiddenSize];
            bF = new double[hiddenSize];
            bO = new double[hiddenSize];
        }

        public double gradientNorm() {
            double sum = 0.0;
            sum += NeuralMath.squaredNorm(wZ) + NeuralMath.squaredNorm(wI)
                    + NeuralMath.squaredNorm(wF) + NeuralMath.squaredNorm(wO);
            sum += NeuralMath.squaredNorm(rZ) + NeuralMath.squaredNorm(rI)
                    + NeuralMath.squaredNorm(rF) + NeuralMath.squaredNorm(rO);
            sum += NeuralMath.squaredNorm(bZ) + NeuralMath.squaredNorm(bI)
                    + NeuralMath.squaredNorm(bF) + NeuralMath.squaredNorm(bO);
            return Math.sqrt(sum);
        }

        public double[][] getInputGradients() {
            double[][] copy = new double[inputGradients.length][];
            for (int i = 0; i < inputGradients.length; i++) {
                copy[i] = inputGradients[i].clone();
            }
            return copy;
        }
    }

    static final class StepCache {
        final double[] input, hPrev, cPrev, nPrev, mPrev;
        final double[] z, inputGate, forgetGate, outputGate;
        final double[] cell, normalizer, p, q;

        StepCache(
                double[] input,
                double[] hPrev,
                double[] cPrev,
                double[] nPrev,
                double[] mPrev,
                double[] z,
                double[] inputGate,
                double[] forgetGate,
                double[] outputGate,
                double[] cell,
                double[] normalizer,
                double[] p,
                double[] q
        ) {
            this.input = input;
            this.hPrev = hPrev;
            this.cPrev = cPrev;
            this.nPrev = nPrev;
            this.mPrev = mPrev;
            this.z = z;
            this.inputGate = inputGate;
            this.forgetGate = forgetGate;
            this.outputGate = outputGate;
            this.cell = cell;
            this.normalizer = normalizer;
            this.p = p;
            this.q = q;
        }
    }

    private record StepResult(double[] output, StepCache cache) {
    }
}
