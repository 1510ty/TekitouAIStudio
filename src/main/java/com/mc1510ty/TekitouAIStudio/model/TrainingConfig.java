package com.mc1510ty.TekitouAIStudio.model;

public record TrainingConfig(
        int targetEpochs,
        double learningRate,
        double maxGradientNorm,

        double adamWeightDecay,
        double adamBeta1,
        double adamBeta2,
        double adamEpsilon,

        long shuffleSeed
) {
    public TrainingConfig {
        if (targetEpochs <= 0) {
            throw new IllegalArgumentException(
                    "Target Epochs must be positive"
            );
        }

        if (!Double.isFinite(learningRate) || learningRate <= 0) {
            throw new IllegalArgumentException(
                    "Learning Rate must be positive and finite"
            );
        }

        if (!Double.isFinite(maxGradientNorm) || maxGradientNorm <= 0) {
            throw new IllegalArgumentException(
                    "Maximum Gradient Norm must be positive and finite"
            );
        }

        if (!Double.isFinite(adamWeightDecay) || adamWeightDecay < 0) {
            throw new IllegalArgumentException(
                    "AdamW Weight Decay must be non-negative and finite"
            );
        }

        if (!Double.isFinite(adamBeta1)
                || adamBeta1 < 0 || adamBeta1 >= 1) {
            throw new IllegalArgumentException(
                    "Adam Beta 1 must be in [0, 1)"
            );
        }

        if (!Double.isFinite(adamBeta2)
                || adamBeta2 < 0 || adamBeta2 >= 1) {
            throw new IllegalArgumentException(
                    "Adam Beta 2 must be in [0, 1)"
            );
        }

        if (!Double.isFinite(adamEpsilon) || adamEpsilon <= 0) {
            throw new IllegalArgumentException(
                    "Adam Epsilon must be positive and finite"
            );
        }
    }
}