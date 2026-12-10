package com.mc1510ty.TekitouAIStudio.model;

import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

public record NewLanguageModelConfig(
        String modelName,
        Path modelSavePath,

        int hiddenSize,
        int embeddingSize,

        List<LayerType> layerTypes,

        TokenizerConfig tokenizerConfig,

        String pretrainingDataPattern,
        String conversationDataPattern,

        TrainingConfig trainingConfig,

        long modelSeed
) {

    public NewLanguageModelConfig {
        Objects.requireNonNull(modelName, "modelName");

        modelName = modelName.strip();

        if (modelName.isBlank()) {
            throw new IllegalArgumentException(
                    "Model name must not be blank"
            );
        }

        Objects.requireNonNull(modelSavePath, "modelSavePath");
        Objects.requireNonNull(layerTypes, "layerTypes");
        Objects.requireNonNull(tokenizerConfig, "tokenizerConfig");
        Objects.requireNonNull(
                pretrainingDataPattern,
                "pretrainingDataPattern"
        );

        Objects.requireNonNull(
                conversationDataPattern,
                "conversationDataPattern"
        );

        if (hiddenSize <= 0) {
            throw new IllegalArgumentException(
                    "Hidden Size must be positive"
            );
        }

        if (embeddingSize <= 0) {
            throw new IllegalArgumentException(
                    "Embedding Size must be positive"
            );
        }

        layerTypes = List.copyOf(layerTypes);

        if (layerTypes.isEmpty()) {
            throw new IllegalArgumentException(
                    "At least one layer is required"
            );
        }
    }

    public record TokenizerConfig(
            boolean createNew,
            int targetVocabularySize,
            int minimumPairFrequency,
            int workerCount,
            Path existingTokenizerPath
    ) {

        public TokenizerConfig {
            if (createNew) {
                if (targetVocabularySize <= 0) {
                    throw new IllegalArgumentException(
                            "Target Vocabulary Size must be positive"
                    );
                }

                if (minimumPairFrequency <= 0) {
                    throw new IllegalArgumentException(
                            "Minimum Pair Frequency must be positive"
                    );
                }

                if (workerCount <= 0) {
                    throw new IllegalArgumentException(
                            "Worker Count must be positive"
                    );
                }
            } else {
                Objects.requireNonNull(
                        existingTokenizerPath,
                        "existingTokenizerPath"
                );
            }
        }
    }
}