package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

public record GenerationConfig(
        int maxNewTokens,
        double temperature,
        int topK,
        double topP,
        double repetitionPenalty,
        long randomSeed
) {
    public GenerationConfig {
        if (maxNewTokens <= 0) {
            throw new IllegalArgumentException(
                    "maxNewTokens must be positive"
            );
        }

        if (!Double.isFinite(temperature) || temperature < 0.0) {
            throw new IllegalArgumentException(
                    "temperature must be finite and non-negative"
            );
        }

        if (topK <= 0) {
            throw new IllegalArgumentException(
                    "topK must be positive"
            );
        }

        if (!Double.isFinite(topP) || topP <= 0.0 || topP > 1.0) {
            throw new IllegalArgumentException(
                    "topP must be in (0, 1]"
            );
        }

        if (!Double.isFinite(repetitionPenalty)
                || repetitionPenalty < 1.0) {
            throw new IllegalArgumentException(
                    "repetitionPenalty must be finite and >= 1"
            );
        }
    }

    public static GenerationConfig defaults() {
        return new GenerationConfig(
                256,
                0.8,
                40,
                0.95,
                1.08,
                System.nanoTime()
        );
    }
}