package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import com.mc1510ty.TekitouAIStudio.AdamWOptimizer;
import com.mc1510ty.TekitouAIStudio.model.LayerType;
import com.mc1510ty.TekitouAIStudio.training.encoding.EncodedSequence;

import java.util.*;

import static com.mc1510ty.TekitouAIStudio.model.LayerType.*;

/**
 * A next-token language model built from a token embedding,
 * stacked sLSTM layers with residual connections,
 * and a vocabulary projection.
 *
 * Training is performed one sequence at a time with BPTT and AdamW.
 */
public final class ScalarLanguageModel {

    private final int vocabularySize;
    private final int embeddingSize;
    private final int hiddenSize;

    private final double[][] embedding;
    private final double[][] outputWeights;
    private final double[] outputBias;

    private final boolean[] outputTokenAllowed;

    private final HybridModel recurrent;

    private final AdamWOptimizer optimizer;

    private final int layerCount;


    public ScalarLanguageModel(
            int vocabularySize,
            ScalarBPEModelConfig config,
            boolean[] outputTokenAllowed
    ) {
        this(
                vocabularySize,
                Objects.requireNonNull(config, "config").embeddingSize(),
                config.hiddenSize(),
                Collections.nCopies(
                        config.layerCount(),
                        LayerType.SCALAR_LSTM
                ),
                config.modelSeed(),
                config.adamWeightDecay(),
                config.adamBeta1(),
                config.adamBeta2(),
                config.adamEpsilon(),
                outputTokenAllowed
        );
    }

    /**
     * Creates a language model with a custom layer architecture.
     */
    public ScalarLanguageModel(
            int vocabularySize,
            int embeddingSize,
            int hiddenSize,
            List<LayerType> layerTypes,
            long modelSeed,
            double adamWeightDecay,
            double adamBeta1,
            double adamBeta2,
            double adamEpsilon,
            boolean[] outputTokenAllowed
    ) {
        if (vocabularySize <= 1) {
            throw new IllegalArgumentException(
                    "vocabularySize must be greater than 1"
            );
        }

        if (embeddingSize <= 0 || hiddenSize <= 0) {
            throw new IllegalArgumentException(
                    "Dimensions must be positive"
            );
        }

        Objects.requireNonNull(layerTypes, "layerTypes");

        List<LayerType> architecture = List.copyOf(layerTypes);

        if (architecture.isEmpty()) {
            throw new IllegalArgumentException(
                    "At least one layer is required"
            );
        }

        this.vocabularySize = vocabularySize;
        this.embeddingSize = embeddingSize;
        this.hiddenSize = hiddenSize;
        this.layerCount = architecture.size();

        if (outputTokenAllowed == null) {
            this.outputTokenAllowed = new boolean[vocabularySize];
            Arrays.fill(this.outputTokenAllowed, true);
        } else {
            if (outputTokenAllowed.length != vocabularySize) {
                throw new IllegalArgumentException(
                        "outputTokenAllowed length must equal vocabularySize"
                );
            }

            this.outputTokenAllowed = outputTokenAllowed.clone();
        }

        boolean hasAllowedToken = false;

        for (boolean allowed : this.outputTokenAllowed) {
            hasAllowedToken |= allowed;
        }

        if (!hasAllowedToken) {
            throw new IllegalArgumentException(
                    "At least one output token must be allowed"
            );
        }

        // Build the configured architecture.
        recurrent = new HybridModel(
                createLayers(
                        embeddingSize,
                        hiddenSize,
                        architecture,
                        modelSeed ^ 0x5DEECE66DL
                )
        );

        Random random = new Random(modelSeed);

        embedding = initializeWeights(
                vocabularySize,
                embeddingSize,
                random
        );

        outputWeights = initializeWeights(
                vocabularySize,
                hiddenSize,
                random
        );

        outputBias = new double[vocabularySize];

        // Register all trainable parameters.
        double[][][] recurrentMatrices =
                recurrent.getParameterMatrices();

        double[][][] optimizerMatrices = Arrays.copyOf(
                recurrentMatrices,
                recurrentMatrices.length + 2
        );

        optimizerMatrices[recurrentMatrices.length] = outputWeights;
        optimizerMatrices[recurrentMatrices.length + 1] = embedding;

        double[][] recurrentVectors =
                recurrent.getParameterVectors();

        double[][] optimizerVectors = Arrays.copyOf(
                recurrentVectors,
                recurrentVectors.length + 1
        );

        optimizerVectors[recurrentVectors.length] = outputBias;

        optimizer = new AdamWOptimizer(
                optimizerMatrices,
                optimizerVectors,
                adamWeightDecay,
                adamBeta1,
                adamBeta2,
                adamEpsilon
        );
    }

    private static List<ModelLayer> createLayers(
            int embeddingSize,
            int hiddenSize,
            List<LayerType> layerTypes,
            long seed
    ) {
        List<ModelLayer> layers = new ArrayList<>(
                layerTypes.size()
        );

        for (int i = 0; i < layerTypes.size(); i++) {

            LayerType type = Objects.requireNonNull(
                    layerTypes.get(i),
                    "layerTypes[" + i + "]"
            );

            int inputSize = i == 0
                    ? embeddingSize
                    : hiddenSize;

            long layerSeed =
                    seed + 0x9E3779B97F4A7C15L * i;

            ModelLayer layer = switch (type) {

                case SCALAR_LSTM ->
                        new ScalarLSTMLayer(
                                inputSize,
                                hiddenSize,
                                layerSeed
                        );

                case MATRIX_LSTM ->
                        throw new UnsupportedOperationException(
                                "Matrix LSTM is not implemented yet"
                        );

                case TRANSFORMER ->
                        throw new UnsupportedOperationException(
                                "Transformer is not implemented yet"
                        );
            };

            layers.add(layer);
        }

        return List.copyOf(layers);
    }

    /** Creates a fresh recurrent state for one independent sequence/conversation. */
    public State newState() {
        return new State(this, recurrent.newState());
    }

    /**
     * Consumes one token and returns logits for the next token.
     * The supplied state is updated and should be reused for subsequent tokens.
     */
    public double[] forward(int tokenId, State state) {
        validateTokenId(tokenId);
        Objects.requireNonNull(state, "state");
        state.validateOwner(this);

        double[] hidden = recurrent.forward(embedding[tokenId], state.recurrentState);
        return project(hidden);
    }

    /**
     * Consumes all supplied tokens in order and returns one next-token logit
     * vector per input token.
     */
    public double[][] forward(int[] tokenIds, State state) {
        Objects.requireNonNull(tokenIds, "tokenIds");
        Objects.requireNonNull(state, "state");
        state.validateOwner(this);

        double[][] logits = new double[tokenIds.length][];
        for (int t = 0; t < tokenIds.length; t++) {
            logits[t] = forward(tokenIds[t], state);
        }
        return logits;
    }

    /** Returns next-token probabilities for one input token. */
    public double[] probabilities(int tokenId, State state) {
        return softmax(forward(tokenId, state));
    }

    /** Returns the most likely next token for one input token. */
    public int predictNextToken(int tokenId, State state) {
        return argmaxAllowed(forward(tokenId, state));
    }

    /**
     * Greedy generation. The prompt updates the recurrent state; only newly
     * generated token IDs are returned.
     */
    public int[] generate(int[] prompt, int maxNewTokens) {
        Objects.requireNonNull(prompt, "prompt");
        if (prompt.length == 0) {
            throw new IllegalArgumentException("prompt must not be empty");
        }
        if (maxNewTokens < 0) {
            throw new IllegalArgumentException("maxNewTokens must not be negative");
        }

        State state = newState();
        double[] nextLogits = null;
        for (int tokenId : prompt) {
            nextLogits = forward(tokenId, state);
        }

        int[] generated = new int[maxNewTokens];
        for (int i = 0; i < maxNewTokens; i++) {
            int nextToken = argmaxAllowed(nextLogits);
            generated[i] = nextToken;
            nextLogits = forward(nextToken, state);
        }
        return generated;
    }

    /**
     * Convenience method for a single teacher-forced training sequence.
     * tokens[0..n-2] are inputs and tokens[1..n-1] are targets.
     */
    public double trainTokens(
            int[] tokens,
            double learningRate,
            double maxGradientNorm
    ) {
        Objects.requireNonNull(tokens, "tokens");
        if (tokens.length < 2) {
            throw new IllegalArgumentException("At least two tokens are required");
        }
        int[] inputs = Arrays.copyOf(tokens, tokens.length - 1);
        int[] targets = Arrays.copyOfRange(tokens, 1, tokens.length);
        return train(inputs, targets, learningRate, maxGradientNorm);
    }

    /** Computes next-token cross-entropy for one shifted token sequence. */
    public double lossTokens(int[] tokens) {
        Objects.requireNonNull(tokens, "tokens");
        if (tokens.length < 2) {
            throw new IllegalArgumentException("At least two tokens are required");
        }
        int[] inputs = Arrays.copyOf(tokens, tokens.length - 1);
        int[] targets = Arrays.copyOfRange(tokens, 1, tokens.length);
        return loss(inputs, targets);
    }

    /**
     * Computes mean next-token cross-entropy without changing model parameters.
     * Each input token predicts the target token at the same array position.
     */
    public double loss(int[] inputTokenIds, int[] targetTokenIds) {
        return loss(inputTokenIds, targetTokenIds, null);
    }

    public double loss(EncodedSequence sequence) {
        Objects.requireNonNull(sequence, "sequence");

        int[] tokenIds = sequence.tokenIds();
        boolean[] mask = sequence.lossMask();

        if (tokenIds.length < 2) {
            throw new IllegalArgumentException("At least two tokens are required");
        }

        int[] inputs = Arrays.copyOf(tokenIds, tokenIds.length - 1);
        int[] targets = Arrays.copyOfRange(tokenIds, 1, tokenIds.length);
        boolean[] targetMask = Arrays.copyOfRange(mask, 1, mask.length);

        return loss(inputs, targets, targetMask);
    }

    private double loss(
            int[] inputTokenIds,
            int[] targetTokenIds,
            boolean[] targetLossMask
    ) {
        validateTrainingData(
                inputTokenIds,
                targetTokenIds,
                targetLossMask
        );

        int supervisedTokenCount = countLossTargets(
                targetLossMask,
                targetTokenIds.length
        );

        if (supervisedTokenCount == 0) {
            return 0.0;
        }

        ForwardPass pass = forwardForTraining(inputTokenIds);

        return calculateLoss(
                pass.logits,
                targetTokenIds,
                targetLossMask
        );
    }

    public double train(
            int[] inputTokenIds,
            int[] targetTokenIds,
            double learningRate,
            double maxGradientNorm
    ) {
        return train(
                inputTokenIds,
                targetTokenIds,
                null,
                learningRate,
                maxGradientNorm
        );
    }

    public double train(
            EncodedSequence sequence,
            double learningRate,
            double maxGradientNorm
    ) {
        Objects.requireNonNull(sequence, "sequence");

        int[] tokenIds = sequence.tokenIds();
        boolean[] mask = sequence.lossMask();

        if (tokenIds.length < 2) {
            throw new IllegalArgumentException("At least two tokens are required");
        }

        int[] inputs = Arrays.copyOf(tokenIds, tokenIds.length - 1);
        int[] targets = Arrays.copyOfRange(tokenIds, 1, tokenIds.length);
        boolean[] targetMask = Arrays.copyOfRange(mask, 1, mask.length);

        return train(
                inputs,
                targets,
                targetMask,
                learningRate,
                maxGradientNorm
        );
    }

    private double train(
            int[] inputTokenIds,
            int[] targetTokenIds,
            boolean[] targetLossMask,
            double learningRate,
            double maxGradientNorm
    ) {
        validateTrainingData(
                inputTokenIds,
                targetTokenIds,
                targetLossMask
        );

        if (!(learningRate > 0.0) || !Double.isFinite(learningRate)) {
            throw new IllegalArgumentException(
                    "learningRate must be finite and positive"
            );
        }

        if (!(maxGradientNorm > 0.0)
                || !Double.isFinite(maxGradientNorm)) {
            throw new IllegalArgumentException(
                    "maxGradientNorm must be finite and positive"
            );
        }

        int sequenceLength = inputTokenIds.length;

        int supervisedTokenCount = countLossTargets(
                targetLossMask,
                sequenceLength
        );

        if (supervisedTokenCount == 0) {
            return 0.0;
        }

        ForwardPass pass = forwardForTraining(inputTokenIds);

        double[][] hidden = pass.hidden;
        double[][] logits = pass.logits;

        double loss = 0.0;

        double[][] hiddenGradients =
                new double[sequenceLength][hiddenSize];

        double[][] outputWeightGradients =
                new double[vocabularySize][hiddenSize];

        double[] outputBiasGradients =
                new double[vocabularySize];

        // Softmax + Cross Entropy backward
        double inverseTokenCount = 1.0 / supervisedTokenCount;

        for (int t = 0; t < sequenceLength; t++) {

            if (targetLossMask != null && !targetLossMask[t]) {
                continue;
            }

            int target = targetTokenIds[t];

            double[] probabilities = softmax(logits[t]);

            loss -= Math.log(
                    Math.max(probabilities[target], 1.0e-300)
            );

            probabilities[target] -= 1.0;

            for (int vocabId = 0; vocabId < vocabularySize; vocabId++) {
                double gradient =
                        probabilities[vocabId] * inverseTokenCount;

                outputBiasGradients[vocabId] += gradient;

                if (gradient == 0.0) {
                    continue;
                }

                double[] weightGradient =
                        outputWeightGradients[vocabId];

                double[] hiddenGradient = hiddenGradients[t];
                double[] outputWeight = outputWeights[vocabId];

                for (int j = 0; j < hiddenSize; j++) {
                    weightGradient[j] += gradient * hidden[t][j];
                    hiddenGradient[j] += outputWeight[j] * gradient;
                }
            }
        }

        loss *= inverseTokenCount;

        // Backpropagation through all sLSTM layers
        HybridModel.Gradients recurrentGradients =
                recurrent.backward(
                        pass.recurrentPass,
                        hiddenGradients
                );

        // Embedding gradients
        double[][] embeddingInputGradients =
                recurrentGradients.getInputGradients();

        double[][] embeddingGradients =
                new double[vocabularySize][embeddingSize];

        for (int t = 0; t < sequenceLength; t++) {
            double[] destination = embeddingGradients[inputTokenIds[t]];
            double[] source = embeddingInputGradients[t];

            for (int j = 0; j < embeddingSize; j++) {
                destination[j] += source[j];
            }
        }

        // Global gradient clipping
        double recurrentNorm = recurrentGradients.gradientNorm();

        double squaredNorm = recurrentNorm * recurrentNorm;
        squaredNorm += squaredNorm(outputWeightGradients);
        squaredNorm += squaredNorm(outputBiasGradients);
        squaredNorm += squaredNorm(embeddingGradients);

        double gradientNorm = Math.sqrt(squaredNorm);

        if (!Double.isFinite(gradientNorm)) {
            throw new IllegalStateException(
                    "Gradient norm is not finite"
            );
        }

        double scale = gradientNorm > maxGradientNorm
                ? maxGradientNorm / gradientNorm
                : 1.0;

        // Collect all weight gradients
        double[][][] recurrentWeightGradients =
                recurrentGradients.getWeightGradients();

        double[][][] allWeightGradients = Arrays.copyOf(
                recurrentWeightGradients,
                recurrentWeightGradients.length + 2
        );

        allWeightGradients[recurrentWeightGradients.length] =
                outputWeightGradients;

        allWeightGradients[recurrentWeightGradients.length + 1] =
                embeddingGradients;

        // Collect all bias gradients
        double[][] recurrentBiasGradients =
                recurrentGradients.getBiasGradients();

        double[][] allBiasGradients = Arrays.copyOf(
                recurrentBiasGradients,
                recurrentBiasGradients.length + 1
        );

        allBiasGradients[recurrentBiasGradients.length] =
                outputBiasGradients;

        // AdamW update
        optimizer.update(
                allWeightGradients,
                allBiasGradients,
                learningRate,
                scale
        );

        return loss;
    }

    public int getVocabularySize() {
        return vocabularySize;
    }

    public int getEmbeddingSize() {
        return embeddingSize;
    }

    public int getHiddenSize() {
        return hiddenSize;
    }

    public boolean isOutputTokenAllowed(int tokenId) {
        validateTokenId(tokenId);
        return outputTokenAllowed[tokenId];
    }

    public int getLayerCount() {
        return layerCount;
    }
    private ForwardPass forwardForTraining(int[] tokenIds) {
        double[][] embedded = new double[tokenIds.length][embeddingSize];

        for (int t = 0; t < tokenIds.length; t++) {
            validateTokenId(tokenIds[t]);

            System.arraycopy(
                    embedding[tokenIds[t]],
                    0,
                    embedded[t],
                    0,
                    embeddingSize
            );
        }

        HybridModel.TrainingPass recurrentPass =
                recurrent.forwardSequenceForTraining(
                        embedded,
                        recurrent.newState()
                );

        double[][] hidden = recurrentPass.getOutputs();
        double[][] logits = new double[tokenIds.length][vocabularySize];

        for (int t = 0; t < tokenIds.length; t++) {
            logits[t] = project(hidden[t]);
        }

        return new ForwardPass(recurrentPass, hidden, logits);
    }

    private double[] project(double[] hidden) {
        double[] logits = new double[vocabularySize];
        for (int vocabId = 0; vocabId < vocabularySize; vocabId++) {
            double sum = outputBias[vocabId];
            double[] weights = outputWeights[vocabId];
            for (int j = 0; j < hiddenSize; j++) {
                sum += weights[j] * hidden[j];
            }
            logits[vocabId] = sum;
        }
        return logits;
    }

    private double calculateLoss(
            double[][] logits,
            int[] targets,
            boolean[] targetLossMask
    ) {
        int supervisedTokenCount = countLossTargets(
                targetLossMask,
                targets.length
        );

        if (supervisedTokenCount == 0) {
            return 0.0;
        }

        double loss = 0.0;

        for (int t = 0; t < logits.length; t++) {

            if (targetLossMask != null && !targetLossMask[t]) {
                continue;
            }

            double[] probabilities = softmax(logits[t]);

            loss -= Math.log(
                    Math.max(probabilities[targets[t]], 1.0e-300)
            );
        }

        return loss / supervisedTokenCount;
    }

    private static int countLossTargets(
            boolean[] lossMask,
            int sequenceLength
    ) {
        if (lossMask == null) {
            return sequenceLength;
        }

        int count = 0;

        for (boolean enabled : lossMask) {
            if (enabled) {
                count++;
            }
        }

        return count;
    }

    private void validateTrainingData(
            int[] inputs,
            int[] targets,
            boolean[] targetLossMask
    ) {
        Objects.requireNonNull(inputs, "inputTokenIds");
        Objects.requireNonNull(targets, "targetTokenIds");

        if (inputs.length == 0 || inputs.length != targets.length) {
            throw new IllegalArgumentException(
                    "Input and target sequences must have the same non-zero length"
            );
        }

        if (targetLossMask != null
                && targetLossMask.length != targets.length) {
            throw new IllegalArgumentException(
                    "targetLossMask length must equal target sequence length"
            );
        }

        for (int i = 0; i < inputs.length; i++) {
            validateTokenId(inputs[i]);
            validateTokenId(targets[i]);

            if (targetLossMask == null || targetLossMask[i]) {
                validateOutputTokenId(targets[i]);
            }
        }
    }

    private void validateTokenId(int tokenId) {
        if (tokenId < 0 || tokenId >= vocabularySize) {
            throw new IllegalArgumentException(
                    "Token ID outside vocabulary: " + tokenId
            );
        }
    }

    private double[] softmax(double[] logits) {

        double max = Double.NEGATIVE_INFINITY;

        for (int i = 0; i < logits.length; i++) {
            if (!outputTokenAllowed[i]) {
                continue;
            }

            if (!Double.isFinite(logits[i])) {
                throw new IllegalStateException(
                        "Allowed logits contain a non-finite value"
                );
            }

            max = Math.max(max, logits[i]);
        }

        double[] probabilities = new double[logits.length];
        double sum = 0.0;

        for (int i = 0; i < logits.length; i++) {
            if (outputTokenAllowed[i]) {
                probabilities[i] = Math.exp(logits[i] - max);
                sum += probabilities[i];
            }
        }

        if (!(sum > 0.0) || !Double.isFinite(sum)) {
            throw new IllegalStateException(
                    "Softmax normalization failed"
            );
        }

        for (int i = 0; i < probabilities.length; i++) {
            if (outputTokenAllowed[i]) {
                probabilities[i] /= sum;
            }
        }

        return probabilities;
    }

    private int argmaxAllowed(double[] values) {

        int bestIndex = -1;
        double bestValue = Double.NEGATIVE_INFINITY;

        for (int i = 0; i < values.length; i++) {
            if (outputTokenAllowed[i] && values[i] > bestValue) {
                bestIndex = i;
                bestValue = values[i];
            }
        }

        if (bestIndex < 0) {
            throw new IllegalStateException(
                    "No output token is allowed"
            );
        }

        return bestIndex;
    }

    private static double[][] initializeWeights(
            int outputSize,
            int inputSize,
            Random random
    ) {
        double limit = Math.sqrt(6.0 / (inputSize + outputSize));
        double[][] weights = new double[outputSize][inputSize];
        for (int output = 0; output < outputSize; output++) {
            for (int input = 0; input < inputSize; input++) {
                weights[output][input] = (random.nextDouble() * 2.0 - 1.0) * limit;
            }
        }
        return weights;
    }

    private static double squaredNorm(double[][] values) {
        double sum = 0.0;
        for (double[] row : values) {
            sum += squaredNorm(row);
        }
        return sum;
    }

    private static double squaredNorm(double[] values) {
        double sum = 0.0;
        for (double value : values) {
            sum += value * value;
        }
        return sum;
    }

    private record ForwardPass(
            HybridModel.TrainingPass recurrentPass,
            double[][] hidden,
            double[][] logits
    ) {
    }

    public static final class State {
        private final ScalarLanguageModel owner;
        private final HybridModel.State recurrentState;

        private State(
                ScalarLanguageModel owner,
                HybridModel.State recurrentState
        ) {
            this.owner = owner;
            this.recurrentState = recurrentState;
        }

        private void validateOwner(ScalarLanguageModel expectedOwner) {
            if (owner != expectedOwner) {
                throw new IllegalArgumentException("State belongs to another language model");
            }
        }

        public void reset() {
            recurrentState.reset();
        }
    }

    private void validateOutputTokenId(int tokenId) {
        validateTokenId(tokenId);

        if (!outputTokenAllowed[tokenId]) {
            throw new IllegalArgumentException(
                    "Target token is excluded from output vocabulary: " + tokenId
            );
        }
    }

    public AdamWOptimizer.Snapshot snapshotTrainingState() {
        return optimizer.snapshot();
    }

    public void restoreTrainingState(
            AdamWOptimizer.Snapshot snapshot
    ) {
        optimizer.restore(snapshot);
    }
}
