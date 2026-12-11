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

        SequenceGradients gradients = computeGradients(
                inputTokenIds,
                targetTokenIds,
                targetLossMask
        );

        if (gradients.targetCount() == 0) {
            return 0.0;
        }

        GradientAccumulator accumulator = newGradientAccumulator();

        accumulator.add(gradients);

        return accumulator.apply(
                learningRate,
                maxGradientNorm
        );
    }

    /**
     * Calculates gradients without modifying model parameters.
     */
    public SequenceGradients computeGradients(
            EncodedSequence sequence
    ) {
        Objects.requireNonNull(sequence, "sequence");

        int[] tokenIds = sequence.tokenIds();
        boolean[] mask = sequence.lossMask();

        if (tokenIds.length < 2) {
            throw new IllegalArgumentException(
                    "At least two tokens are required"
            );
        }

        return computeGradients(
                Arrays.copyOf(tokenIds, tokenIds.length - 1),
                Arrays.copyOfRange(tokenIds, 1, tokenIds.length),
                Arrays.copyOfRange(mask, 1, mask.length)
        );
    }

    private SequenceGradients computeGradients(
            int[] inputTokenIds,
            int[] targetTokenIds,
            boolean[] targetLossMask
    ) {
        validateTrainingData(
                inputTokenIds,
                targetTokenIds,
                targetLossMask
        );

        int sequenceLength = inputTokenIds.length;

        int supervisedTokenCount = countLossTargets(
                targetLossMask,
                sequenceLength
        );

        if (supervisedTokenCount == 0) {
            return new SequenceGradients(
                    this,
                    0.0,
                    0,
                    null,
                    null
            );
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

        double inverseTokenCount = 1.0 / supervisedTokenCount;

        // Softmax + Cross Entropy backward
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

            for (int vocabId = 0;
                 vocabId < vocabularySize;
                 vocabId++) {

                double gradient =
                        probabilities[vocabId] * inverseTokenCount;

                outputBiasGradients[vocabId] += gradient;

                if (gradient == 0.0) {
                    continue;
                }

                double[] weightGradient =
                        outputWeightGradients[vocabId];

                double[] hiddenGradient =
                        hiddenGradients[t];

                double[] outputWeight =
                        outputWeights[vocabId];

                for (int j = 0; j < hiddenSize; j++) {
                    weightGradient[j] += gradient * hidden[t][j];
                    hiddenGradient[j] += outputWeight[j] * gradient;
                }
            }
        }

        loss *= inverseTokenCount;

        // BPTT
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

            double[] destination =
                    embeddingGradients[inputTokenIds[t]];

            double[] source =
                    embeddingInputGradients[t];

            for (int j = 0; j < embeddingSize; j++) {
                destination[j] += source[j];
            }
        }

        // Collect all weight gradients
        double[][][] recurrentWeightGradients =
                recurrentGradients.getWeightGradients();

        double[][][] allWeightGradients =
                Arrays.copyOf(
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

        double[][] allBiasGradients =
                Arrays.copyOf(
                        recurrentBiasGradients,
                        recurrentBiasGradients.length + 1
                );

        allBiasGradients[recurrentBiasGradients.length] =
                outputBiasGradients;

        return new SequenceGradients(
                this,
                loss,
                supervisedTokenCount,
                allWeightGradients,
                allBiasGradients
        );
    }

    public GradientAccumulator newGradientAccumulator() {
        return new GradientAccumulator(this);
    }

    private double[][][] getAllParameterMatrices() {

        double[][][] recurrentMatrices =
                recurrent.getParameterMatrices();

        double[][][] result =
                Arrays.copyOf(
                        recurrentMatrices,
                        recurrentMatrices.length + 2
                );

        result[recurrentMatrices.length] = outputWeights;
        result[recurrentMatrices.length + 1] = embedding;

        return result;
    }

    private static double[][][] zeroLike(double[][][] source) {

        double[][][] result = new double[source.length][][];

        for (int g = 0; g < source.length; g++) {

            result[g] = new double[source[g].length][];

            for (int i = 0; i < source[g].length; i++) {
                result[g][i] = new double[source[g][i].length];
            }
        }

        return result;
    }

    private static double[][] zeroLike(double[][] source) {

        double[][] result = new double[source.length][];

        for (int i = 0; i < source.length; i++) {
            result[i] = new double[source[i].length];
        }

        return result;
    }

    private static double squaredNorm(double[][][] values) {

        double sum = 0.0;

        for (double[][] matrix : values) {
            sum += squaredNorm(matrix);
        }

        return sum;
    }

    private double[][] getAllParameterVectors() {

        double[][] recurrentVectors =
                recurrent.getParameterVectors();

        double[][] result =
                Arrays.copyOf(
                        recurrentVectors,
                        recurrentVectors.length + 1
                );

        result[recurrentVectors.length] = outputBias;

        return result;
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

    /**
     * Gradients produced by one independent sequence.
     *
     * Gradients are averaged over that sequence's supervised tokens.
     * No model parameters are modified.
     */
    public static final class SequenceGradients {

        private final ScalarLanguageModel owner;

        private final double loss;
        private final int targetCount;

        private final double[][][] weightGradients;
        private final double[][] biasGradients;

        private SequenceGradients(
                ScalarLanguageModel owner,
                double loss,
                int targetCount,
                double[][][] weightGradients,
                double[][] biasGradients
        ) {
            this.owner = owner;
            this.loss = loss;
            this.targetCount = targetCount;
            this.weightGradients = weightGradients;
            this.biasGradients = biasGradients;
        }

        public double loss() {
            return loss;
        }

        public int targetCount() {
            return targetCount;
        }
    }

    /**
     * Aggregates sequence gradients using target-token weighting.
     *
     * Intended to be updated by one aggregation thread after Workers finish.
     */
    public static final class GradientAccumulator {

        private final ScalarLanguageModel owner;

        private final double[][][] weightGradients;
        private final double[][] biasGradients;

        private double weightedLoss;
        private long targetCount;
        private int sequenceCount;

        private boolean applied;

        private GradientAccumulator(ScalarLanguageModel owner) {

            this.owner = owner;

            weightGradients = zeroLike(
                    owner.getAllParameterMatrices()
            );

            biasGradients = zeroLike(
                    owner.getAllParameterVectors()
            );
        }

        public void add(SequenceGradients gradients) {

            Objects.requireNonNull(gradients, "gradients");

            if (applied) {
                throw new IllegalStateException(
                        "Gradient accumulator has already been applied"
                );
            }

            if (gradients.owner != owner) {
                throw new IllegalArgumentException(
                        "Gradients belong to another model"
                );
            }

            if (gradients.targetCount == 0) {
                return;
            }

            long nextTargetCount = Math.addExact(
                    targetCount,
                    gradients.targetCount
            );

            double weight = gradients.targetCount;

            for (int g = 0; g < weightGradients.length; g++) {
                for (int i = 0; i < weightGradients[g].length; i++) {
                    for (int j = 0; j < weightGradients[g][i].length; j++) {

                        weightGradients[g][i][j] +=
                                gradients.weightGradients[g][i][j] * weight;
                    }
                }
            }

            for (int g = 0; g < biasGradients.length; g++) {
                for (int i = 0; i < biasGradients[g].length; i++) {

                    biasGradients[g][i] +=
                            gradients.biasGradients[g][i] * weight;
                }
            }

            weightedLoss += gradients.loss * weight;
            targetCount = nextTargetCount;
            sequenceCount++;
        }

        /**
         * Averages gradients, performs global clipping,
         * and executes exactly one AdamW update.
         *
         * @return token-weighted mean loss
         */
        public double apply(
                double learningRate,
                double maxGradientNorm
        ) {

            if (applied) {
                throw new IllegalStateException(
                        "Gradient accumulator has already been applied"
                );
            }

            if (targetCount == 0) {
                throw new IllegalStateException(
                        "No supervised tokens were accumulated"
                );
            }

            if (!(learningRate > 0.0)
                    || !Double.isFinite(learningRate)) {
                throw new IllegalArgumentException(
                        "Invalid learning rate"
                );
            }

            if (!(maxGradientNorm > 0.0)
                    || !Double.isFinite(maxGradientNorm)) {
                throw new IllegalArgumentException(
                        "Invalid maximum gradient norm"
                );
            }

            double inverseTokenCount = 1.0 / targetCount;

            // Token-weighted average
            for (double[][] matrix : weightGradients) {
                for (double[] row : matrix) {
                    for (int j = 0; j < row.length; j++) {
                        row[j] *= inverseTokenCount;
                    }
                }
            }

            for (double[] vector : biasGradients) {
                for (int i = 0; i < vector.length; i++) {
                    vector[i] *= inverseTokenCount;
                }
            }

            // Global gradient clipping
            double squaredNorm =
                    ScalarLanguageModel.squaredNorm(weightGradients)
                            + ScalarLanguageModel.squaredNorm(biasGradients);

            double gradientNorm = Math.sqrt(squaredNorm);

            if (!Double.isFinite(gradientNorm)) {
                throw new IllegalStateException(
                        "Gradient norm is not finite"
                );
            }

            double gradientScale =
                    gradientNorm > maxGradientNorm
                            ? maxGradientNorm / gradientNorm
                            : 1.0;

            // One optimizer update for the entire batch.
            owner.optimizer.update(
                    weightGradients,
                    biasGradients,
                    learningRate,
                    gradientScale
            );

            applied = true;

            return weightedLoss / targetCount;
        }

        public long targetCount() {
            return targetCount;
        }

        public int sequenceCount() {
            return sequenceCount;
        }

        public double weightedLoss() {
            return weightedLoss;
        }

        public void merge(GradientAccumulator other) {
            Objects.requireNonNull(other, "other");

            if (other == this) {
                throw new IllegalArgumentException(
                        "Cannot merge an accumulator into itself"
                );
            }

            if (applied || other.applied) {
                throw new IllegalStateException(
                        "Cannot merge an applied accumulator"
                );
            }

            if (other.owner != owner) {
                throw new IllegalArgumentException(
                        "Accumulators belong to different models"
                );
            }

            long mergedTargetCount = Math.addExact(
                    targetCount,
                    other.targetCount
            );

            int mergedSequenceCount = Math.addExact(
                    sequenceCount,
                    other.sequenceCount
            );

            for (int g = 0; g < weightGradients.length; g++) {
                for (int i = 0; i < weightGradients[g].length; i++) {
                    for (int j = 0; j < weightGradients[g][i].length; j++) {
                        weightGradients[g][i][j] +=
                                other.weightGradients[g][i][j];
                    }
                }
            }

            for (int g = 0; g < biasGradients.length; g++) {
                for (int i = 0; i < biasGradients[g].length; i++) {
                    biasGradients[g][i] += other.biasGradients[g][i];
                }
            }

            weightedLoss += other.weightedLoss;
            targetCount = mergedTargetCount;
            sequenceCount = mergedSequenceCount;
        }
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
