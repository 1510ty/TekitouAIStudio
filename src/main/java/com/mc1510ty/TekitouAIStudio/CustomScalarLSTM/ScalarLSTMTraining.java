package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import java.util.Objects;

/** BPTT and parameter-update routines for CustomScalarLSTM. */
final class ScalarLSTMTraining {

    private ScalarLSTMTraining() {
    }

    static CustomScalarLSTM.Gradients backward(
            CustomScalarLSTM model,
            CustomScalarLSTM.TrainingPass pass,
            double[][] outputGradients
    ) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(pass, "pass");
        Objects.requireNonNull(outputGradients, "outputGradients");

        if (pass.owner != model) {
            throw new IllegalArgumentException("TrainingPass belongs to another model");
        }

        if (pass.caches.length != outputGradients.length) {
            throw new IllegalArgumentException("Output gradient sequence length mismatch");
        }

        int inputSize = model.inputSize;
        int hiddenSize = model.hiddenSize;
        ScalarLSTMParameters p = model.parameters;

        CustomScalarLSTM.Gradients gradients = new CustomScalarLSTM.Gradients(
                model, pass.caches.length, inputSize, hiddenSize
        );

        double[] dHiddenNext = new double[hiddenSize];
        double[] dCellNext = new double[hiddenSize];
        double[] dNormalizerNext = new double[hiddenSize];
        double[] dStabilizerNext = new double[hiddenSize];

        for (int t = pass.caches.length - 1; t >= 0; t--) {
            CustomScalarLSTM.StepCache cache = pass.caches[t];
            double[] externalDh = outputGradients[t];

            if (externalDh == null || externalDh.length != hiddenSize) {
                throw new IllegalArgumentException(
                        "Expected output gradient size " + hiddenSize + " at timestep " + t
                );
            }

            double[] dZPre = new double[hiddenSize];
            double[] dIPre = new double[hiddenSize];
            double[] dFPre = new double[hiddenSize];
            double[] dOPre = new double[hiddenSize];

            double[] dCellPrev = new double[hiddenSize];
            double[] dNormalizerPrev = new double[hiddenSize];
            double[] dStabilizerPrev = new double[hiddenSize];
            double[] dHiddenPrev = new double[hiddenSize];

            for (int j = 0; j < hiddenSize; j++) {
                double dh = externalDh[j] + dHiddenNext[j];

                double c = cache.cell[j];
                double n = Math.max(cache.normalizer[j], 1.0e-12);
                double o = cache.outputGate[j];

                double dOutputGate = dh * c / n;
                double dc = dCellNext[j] + dh * o / n;
                double dn = dNormalizerNext[j] - dh * o * c / (n * n);

                // c_t = fBar * c_(t-1) + iBar * z_t
                // n_t = fBar * n_(t-1) + iBar
                double dInputBar = dc * cache.z[j] + dn;
                double dForgetBar = dc * cache.cPrev[j]
                        + dn * cache.nPrev[j];

                double dInputLog = dInputBar * cache.inputGate[j];
                double dForgetLog = dForgetBar * cache.forgetGate[j];

                // Backpropagate through the stabilizing max().
                double dCurrentM = dStabilizerNext[j]
                        - dInputLog - dForgetLog;
                double dP = 0.0;
                double dQ = 0.0;

                if (cache.p[j] >= cache.q[j]) {
                    dP = dCurrentM;
                } else {
                    dQ = dCurrentM;
                }

                dIPre[j] = dInputLog + dQ;
                dFPre[j] = dForgetLog + dP;
                dOPre[j] = dOutputGate * o * (1.0 - o);
                dZPre[j] = dc * cache.inputGate[j]
                        * (1.0 - cache.z[j] * cache.z[j]);

                dCellPrev[j] = dc * cache.forgetGate[j];
                dNormalizerPrev[j] = dn * cache.forgetGate[j];
                dStabilizerPrev[j] = dP;
            }

            NeuralMath.accumulateAffineGradients(
                    dZPre, cache.input, cache.hPrev,
                    p.wZ, p.rZ, gradients.wZ, gradients.rZ, gradients.bZ,
                    gradients.inputGradients[t], dHiddenPrev
            );
            NeuralMath.accumulateAffineGradients(
                    dIPre, cache.input, cache.hPrev,
                    p.wI, p.rI, gradients.wI, gradients.rI, gradients.bI,
                    gradients.inputGradients[t], dHiddenPrev
            );
            NeuralMath.accumulateAffineGradients(
                    dFPre, cache.input, cache.hPrev,
                    p.wF, p.rF, gradients.wF, gradients.rF, gradients.bF,
                    gradients.inputGradients[t], dHiddenPrev
            );
            NeuralMath.accumulateAffineGradients(
                    dOPre, cache.input, cache.hPrev,
                    p.wO, p.rO, gradients.wO, gradients.rO, gradients.bO,
                    gradients.inputGradients[t], dHiddenPrev
            );

            dHiddenNext = dHiddenPrev;
            dCellNext = dCellPrev;
            dNormalizerNext = dNormalizerPrev;
            dStabilizerNext = dStabilizerPrev;
        }

        return gradients;
    }

    static void applyGradients(
            CustomScalarLSTM model,
            CustomScalarLSTM.Gradients gradients,
            double learningRate,
            double maxGradientNorm
    ) {
        Objects.requireNonNull(gradients, "gradients");

        if (gradients.owner != model) {
            throw new IllegalArgumentException("Gradients belong to another model");
        }
        if (!(learningRate > 0.0) || !Double.isFinite(learningRate)) {
            throw new IllegalArgumentException("learningRate must be finite and positive");
        }
        if (!(maxGradientNorm > 0.0) || !Double.isFinite(maxGradientNorm)) {
            throw new IllegalArgumentException("maxGradientNorm must be finite and positive");
        }

        double norm = gradients.gradientNorm();
        if (!Double.isFinite(norm)) {
            throw new IllegalStateException("Gradient norm is not finite");
        }

        double scale = norm > maxGradientNorm ? maxGradientNorm / norm : 1.0;
        ScalarLSTMParameters p = model.parameters;

        NeuralMath.update(p.wZ, gradients.wZ, learningRate, scale);
        NeuralMath.update(p.wI, gradients.wI, learningRate, scale);
        NeuralMath.update(p.wF, gradients.wF, learningRate, scale);
        NeuralMath.update(p.wO, gradients.wO, learningRate, scale);
        NeuralMath.update(p.rZ, gradients.rZ, learningRate, scale);
        NeuralMath.update(p.rI, gradients.rI, learningRate, scale);
        NeuralMath.update(p.rF, gradients.rF, learningRate, scale);
        NeuralMath.update(p.rO, gradients.rO, learningRate, scale);
        NeuralMath.update(p.bZ, gradients.bZ, learningRate, scale);
        NeuralMath.update(p.bI, gradients.bI, learningRate, scale);
        NeuralMath.update(p.bF, gradients.bF, learningRate, scale);
        NeuralMath.update(p.bO, gradients.bO, learningRate, scale);
    }

    static double trainMSE(
            CustomScalarLSTM model,
            double[][] inputs,
            double[][] targets,
            double learningRate
    ) {
        Objects.requireNonNull(inputs, "inputs");
        Objects.requireNonNull(targets, "targets");

        if (inputs.length == 0 || inputs.length != targets.length) {
            throw new IllegalArgumentException(
                    "Inputs and targets must have the same non-zero length"
            );
        }

        CustomScalarLSTM.TrainingPass pass =
                model.forwardSequenceForTraining(inputs, model.newState());
        double[][] outputs = pass.outputs;
        double[][] outputGradients = new double[outputs.length][model.hiddenSize];
        double loss = 0.0;
        double denominator = (double) outputs.length * model.hiddenSize;

        for (int t = 0; t < outputs.length; t++) {
            if (targets[t] == null || targets[t].length != model.hiddenSize) {
                throw new IllegalArgumentException("Target size mismatch at timestep " + t);
            }

            for (int j = 0; j < model.hiddenSize; j++) {
                double error = outputs[t][j] - targets[t][j];
                loss += 0.5 * error * error / denominator;
                outputGradients[t][j] = error / denominator;
            }
        }

        CustomScalarLSTM.Gradients gradients = model.backward(pass, outputGradients);
        model.applyGradients(gradients, learningRate, 1.0);
        return loss;
    }
}
