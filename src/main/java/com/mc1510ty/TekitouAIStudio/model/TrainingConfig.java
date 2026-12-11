package com.mc1510ty.TekitouAIStudio.model;

public record TrainingConfig(
        int targetEpochs,
        double learningRate,
        double maxGradientNorm,

        double adamWeightDecay,
        double adamBeta1,
        double adamBeta2,
        double adamEpsilon,

        long shuffleSeed,

        int trainingWorkerCount,
        int batchSize
) {
    public TrainingConfig(
            int targetEpochs,
            double learningRate,
            double maxGradientNorm,
            double adamWeightDecay,
            double adamBeta1,
            double adamBeta2,
            double adamEpsilon,
            long shuffleSeed
    ) {
        this(
                targetEpochs,
                learningRate,
                maxGradientNorm,
                adamWeightDecay,
                adamBeta1,
                adamBeta2,
                adamEpsilon,
                shuffleSeed,
                defaultTrainingWorkerCount(),
                defaultBatchSize()
        );
    }

    private static int defaultTrainingWorkerCount() {
        return Math.clamp(
                Runtime.getRuntime().availableProcessors(),
                1,
                12
        );
    }

    private static int defaultBatchSize() {
        return Math.max(
                16,
                defaultTrainingWorkerCount() * 2
        );
    }

    public TrainingConfig {
        if (trainingWorkerCount <= 0) {
            throw new IllegalArgumentException(
                    "Training Worker Count must be positive"
            );
        }

        if (batchSize <= 0) {
            throw new IllegalArgumentException(
                    "Batch Size must be positive"
            );
        }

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