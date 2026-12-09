package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import java.util.Arrays;
import java.util.Objects;
import java.util.Random;

/**
 * A next-token language model built from a token embedding, one sLSTM layer,
 * and a vocabulary projection.
 *
 * Training is performed one sequence at a time with BPTT and SGD.
 */
public final class ScalarLanguageModel {

    private final int vocabularySize;
    private final int embeddingSize;
    private final int hiddenSize;

    private final double[][] embedding;
    private final double[][] outputWeights;
    private final double[] outputBias;

    private final boolean[] outputTokenAllowed;

    private final CustomScalarLSTM recurrent;

    public ScalarLanguageModel(
            int vocabularySize,
            int embeddingSize,
            int hiddenSize,
            long seed
    ) {
        this(vocabularySize, embeddingSize, hiddenSize, seed, null);
    }

    public ScalarLanguageModel(
            int vocabularySize,
            int embeddingSize,
            int hiddenSize,
            long seed,
            boolean[] outputTokenAllowed
    ) {
        if (vocabularySize <= 1) {
            throw new IllegalArgumentException(
                    "vocabularySize must be greater than 1"
            );
        }
        if (embeddingSize <= 0 || hiddenSize <= 0) {
            throw new IllegalArgumentException(
                    "Embedding and hidden sizes must be positive"
            );
        }

        this.vocabularySize = vocabularySize;
        this.embeddingSize = embeddingSize;
        this.hiddenSize = hiddenSize;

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

        Random random = new Random(seed);

        embedding = initializeWeights(
                vocabularySize, embeddingSize, random
        );

        outputWeights = initializeWeights(
                vocabularySize, hiddenSize, random
        );

        outputBias = new double[vocabularySize];

        recurrent = new CustomScalarLSTM(
                embeddingSize,
                hiddenSize,
                seed ^ 0x5DEECE66DL
        );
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
        validateTrainingData(inputTokenIds, targetTokenIds);
        ForwardPass pass = forwardForTraining(inputTokenIds);
        return calculateLoss(pass.logits, targetTokenIds);
    }

    /**
     * Performs one SGD update on an aligned input/target sequence.
     * Returns the loss measured before the update.
     */
    public double train(
            int[] inputTokenIds,
            int[] targetTokenIds,
            double learningRate,
            double maxGradientNorm
    ) {
        validateTrainingData(inputTokenIds, targetTokenIds);
        if (!(learningRate > 0.0) || !Double.isFinite(learningRate)) {
            throw new IllegalArgumentException("learningRate must be finite and positive");
        }
        if (!(maxGradientNorm > 0.0) || !Double.isFinite(maxGradientNorm)) {
            throw new IllegalArgumentException("maxGradientNorm must be finite and positive");
        }

        ForwardPass pass = forwardForTraining(inputTokenIds);
        double[][] hidden = pass.hidden;
        double[][] logits = pass.logits;
        int sequenceLength = inputTokenIds.length;

        double loss = 0.0;
        double[][] hiddenGradients = new double[sequenceLength][hiddenSize];
        double[][] outputWeightGradients = new double[vocabularySize][hiddenSize];
        double[] outputBiasGradients = new double[vocabularySize];

        // Softmax + cross-entropy backward.
        for (int t = 0; t < sequenceLength; t++) {
            int target = targetTokenIds[t];
            double[] probabilities = softmax(logits[t]);
            loss -= Math.log(Math.max(probabilities[target], 1.0e-300));

            probabilities[target] -= 1.0;
            double inverseSequenceLength = 1.0 / sequenceLength;

            for (int vocabId = 0; vocabId < vocabularySize; vocabId++) {
                double gradient = probabilities[vocabId] * inverseSequenceLength;
                outputBiasGradients[vocabId] += gradient;

                if (gradient == 0.0) {
                    continue;
                }

                double[] weightGradient = outputWeightGradients[vocabId];
                double[] hiddenGradient = hiddenGradients[t];
                double[] outputWeight = outputWeights[vocabId];

                for (int j = 0; j < hiddenSize; j++) {
                    weightGradient[j] += gradient * hidden[t][j];
                    hiddenGradient[j] += outputWeight[j] * gradient;
                }
            }
        }
        loss /= sequenceLength;

        // Backpropagate through the sLSTM into the embedding vectors.
        CustomScalarLSTM.Gradients recurrentGradients =
                recurrent.backward(pass.recurrentPass, hiddenGradients);
        double[][] embeddingInputGradients = recurrentGradients.getInputGradients();
        double[][] embeddingGradients = new double[vocabularySize][embeddingSize];

        for (int t = 0; t < sequenceLength; t++) {
            double[] destination = embeddingGradients[inputTokenIds[t]];
            double[] source = embeddingInputGradients[t];
            for (int j = 0; j < embeddingSize; j++) {
                destination[j] += source[j];
            }
        }

        // Clip all trainable parts using one global gradient norm.
        double squaredNorm = recurrentGradients.gradientNorm();
        squaredNorm *= squaredNorm;
        squaredNorm += squaredNorm(outputWeightGradients);
        squaredNorm += squaredNorm(outputBiasGradients);
        squaredNorm += squaredNorm(embeddingGradients);
        double gradientNorm = Math.sqrt(squaredNorm);

        if (!Double.isFinite(gradientNorm)) {
            throw new IllegalStateException("Gradient norm is not finite");
        }

        double scale = gradientNorm > maxGradientNorm
                ? maxGradientNorm / gradientNorm
                : 1.0;
        double effectiveLearningRate = learningRate * scale;

        recurrent.applyGradients(
                recurrentGradients,
                effectiveLearningRate,
                Double.MAX_VALUE
        );
        NeuralMath.update(outputWeights, outputWeightGradients, effectiveLearningRate, 1.0);
        NeuralMath.update(outputBias, outputBiasGradients, effectiveLearningRate, 1.0);
        NeuralMath.update(embedding, embeddingGradients, effectiveLearningRate, 1.0);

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

    /** Runs a small, deterministic language-model smoke test. */
    public static void runSelfTest() {
        ScalarLanguageModel model = new ScalarLanguageModel(8, 8, 16, 1510L);

        int[] sequence = {
                1, 2, 3, 1, 2, 3, 1, 2, 3,
                1, 2, 3, 1, 2, 3, 1, 2, 3
        };
        int[] inputs = Arrays.copyOf(sequence, sequence.length - 1);
        int[] targets = Arrays.copyOfRange(sequence, 1, sequence.length);

        System.out.println("=== sLSTM Language Model Test ===");
        System.out.println("Vocabulary Size: " + model.vocabularySize);
        System.out.println("Embedding Size: " + model.embeddingSize);
        System.out.println("Hidden Size: " + model.hiddenSize);

        double initialLoss = model.loss(inputs, targets);
        double lastLoss = initialLoss;
        for (int epoch = 0; epoch < 500; epoch++) {
            lastLoss = model.train(inputs, targets, 0.05, 1.0);
        }
        double finalLoss = model.loss(inputs, targets);

        if (!Double.isFinite(initialLoss) || !Double.isFinite(finalLoss)
                || finalLoss >= initialLoss) {
            throw new IllegalStateException("Language model training test failed");
        }

        System.out.printf("Initial Loss: %.6f%n", initialLoss);
        System.out.printf("Last Training Loss: %.6f%n", lastLoss);
        System.out.printf("Final Loss: %.6f%n", finalLoss);

        double[] probabilities = model.probabilities(1, model.newState());
        double probabilitySum = 0.0;
        for (double probability : probabilities) {
            if (!Double.isFinite(probability) || probability < 0.0) {
                throw new IllegalStateException("Invalid softmax probability");
            }
            probabilitySum += probability;
        }
        if (Math.abs(probabilitySum - 1.0) > 1.0e-10) {
            throw new IllegalStateException("Softmax probabilities do not sum to 1");
        }

        System.out.printf("Softmax Sum: %.12f%n", probabilitySum);

        int[] generated = model.generate(new int[]{1, 2, 3}, 12);
        System.out.println("Greedy Generation: " + Arrays.toString(generated));
        System.out.println("Expected Pattern:  [1, 2, 3, 1, 2, 3, ...]");
        System.out.println("sLSTM Language Model Test Completed.");
    }

    private ForwardPass forwardForTraining(int[] tokenIds) {
        double[][] embedded = new double[tokenIds.length][embeddingSize];
        for (int t = 0; t < tokenIds.length; t++) {
            validateTokenId(tokenIds[t]);
            System.arraycopy(embedding[tokenIds[t]], 0, embedded[t], 0, embeddingSize);
        }

        CustomScalarLSTM.TrainingPass recurrentPass =
                recurrent.forwardSequenceForTraining(embedded, recurrent.newState());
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

    private double calculateLoss(double[][] logits, int[] targets) {
        double loss = 0.0;
        for (int t = 0; t < logits.length; t++) {
            double[] probabilities = softmax(logits[t]);
            loss -= Math.log(Math.max(probabilities[targets[t]], 1.0e-300));
        }
        return loss / logits.length;
    }

    private void validateTrainingData(int[] inputs, int[] targets) {
        Objects.requireNonNull(inputs, "inputTokenIds");
        Objects.requireNonNull(targets, "targetTokenIds");
        if (inputs.length == 0 || inputs.length != targets.length) {
            throw new IllegalArgumentException(
                    "Input and target sequences must have the same non-zero length"
            );
        }
        for (int i = 0; i < inputs.length; i++) {
            validateTokenId(inputs[i]);
            validateTokenId(targets[i]);
            validateTokenId(inputs[i]);
            validateOutputTokenId(targets[i]);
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
            CustomScalarLSTM.TrainingPass recurrentPass,
            double[][] hidden,
            double[][] logits
    ) {
    }

    public static final class State {
        private final ScalarLanguageModel owner;
        private final ScalarLSTMState recurrentState;

        private State(ScalarLanguageModel owner, ScalarLSTMState recurrentState) {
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
}
