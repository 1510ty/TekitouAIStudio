package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import java.util.Arrays;

/** Recurrent state carried between timesteps. */
public class ScalarLSTMState {

    final double[] cell;
    final double[] normalizer;
    final double[] stabilizer;
    final double[] hidden;

    public ScalarLSTMState(int hiddenSize) {
        if (hiddenSize <= 0) {
            throw new IllegalArgumentException("hiddenSize must be positive");
        }

        cell = new double[hiddenSize];
        normalizer = new double[hiddenSize];
        stabilizer = new double[hiddenSize];
        hidden = new double[hiddenSize];
    }

    public void reset() {
        Arrays.fill(cell, 0.0);
        Arrays.fill(normalizer, 0.0);
        Arrays.fill(stabilizer, 0.0);
        Arrays.fill(hidden, 0.0);
    }

    public double[] getHiddenState() {
        return hidden.clone();
    }

    void validateSize(int expectedSize) {
        if (hidden.length != expectedSize) {
            throw new IllegalArgumentException("State size mismatch");
        }
    }
}
