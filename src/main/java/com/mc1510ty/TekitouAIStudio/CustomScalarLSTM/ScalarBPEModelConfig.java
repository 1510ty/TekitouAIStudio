package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import com.mc1510ty.TekitouAIStudio.tokenizer.training.BPETrainingConfig;

public record ScalarBPEModelConfig(
        // Model architecture
        int embeddingSize,
        int hiddenSize,
        int layerCount,

        // Training
        int epochs,
        double learningRate,
        double maxGradientNorm,

        // Random seeds
        long modelSeed,
        long shuffleSeed,

        // BPE
        int bpeTargetVocabSize,
        int bpeMinPairFrequency,
        int bpeWorkerCount,

        // AdamW
        double adamWeightDecay,
        double adamBeta1,
        double adamBeta2,
        double adamEpsilon
) {

    public ScalarBPEModelConfig {
        if (embeddingSize <= 0 || hiddenSize <= 0 || layerCount <= 0) {
            throw new IllegalArgumentException("Invalid model dimensions");
        }

        if (epochs <= 0
                || !(learningRate > 0.0)
                || !(maxGradientNorm > 0.0)) {
            throw new IllegalArgumentException("Invalid training settings");
        }

        if (bpeTargetVocabSize <= 256
                || bpeMinPairFrequency <= 0
                || bpeWorkerCount <= 0) {
            throw new IllegalArgumentException("Invalid BPE settings");
        }

        if (adamWeightDecay < 0.0
                || !Double.isFinite(adamWeightDecay)
                || !(adamBeta1 >= 0.0 && adamBeta1 < 1.0)
                || !(adamBeta2 >= 0.0 && adamBeta2 < 1.0)
                || !(adamEpsilon > 0.0)) {
            throw new IllegalArgumentException("Invalid AdamW settings");
        }
    }

    public static ScalarBPEModelConfig defaults() {
        int workers = Math.max(
                1,
                Math.min(4, Runtime.getRuntime().availableProcessors())
        );

        return new ScalarBPEModelConfig(
                64,             // Embedding Size
                128,            // Hidden Size
                4,              // Layer Count

                30,             // Epochs
                0.01,           // Learning Rate
                1.0,            // Max Gradient Norm

                1510L,          // Model Seed
                1510L,          // Shuffle Seed

                1024,            // BPE Target Vocabulary Size
                2,              // BPE Minimum Pair Frequency
                workers,        // BPE Worker Count

                0.01,           // AdamW Weight Decay
                0.9,            // AdamW Beta1
                0.999,          // AdamW Beta2
                1.0e-8          // AdamW Epsilon
        );
    }

    public BPETrainingConfig createBPETrainingConfig() {
        return new BPETrainingConfig(
                bpeTargetVocabSize,
                bpeMinPairFrequency,
                bpeWorkerCount
        );
    }
}