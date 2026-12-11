package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import com.mc1510ty.TekitouAIStudio.tokenizer.ByteLevelBPE;
import com.mc1510ty.TekitouAIStudio.tokenizer.SpecialTokens;
import com.mc1510ty.TekitouAIStudio.training.data.TrainingData;
import com.mc1510ty.TekitouAIStudio.training.encoding.ConversationTokenEncoder;
import com.mc1510ty.TekitouAIStudio.training.encoding.EncodedSequence;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Random;

/**
 * Incremental multi-turn conversation generation using persistent sLSTM state.
 */
public final class ConversationSession {

    private final ScalarLanguageModel model;
    private final ByteLevelBPE tokenizer;
    private final ConversationTokenEncoder encoder;
    private final GenerationConfig config;
    private final Random random;

    private ScalarLanguageModel.State state;
    private double[] nextLogits;

    private long completedTurns;

    // Generation work buffers
    private int[] candidateTokenIds;
    private double[] candidateScores;
    private double[] samplingWeights;
    private boolean[] repeatedTokens;

    private final int[] generatedTokens;
    private final int[] pendingText;

    ConversationSession(
            ScalarLanguageModel model,
            ByteLevelBPE tokenizer,
            ConversationTokenEncoder encoder,
            GenerationConfig config
    ) {
        this.model = Objects.requireNonNull(model);
        this.tokenizer = Objects.requireNonNull(tokenizer);
        this.encoder = Objects.requireNonNull(encoder);
        this.config = Objects.requireNonNull(config);

        this.random = new Random(config.randomSeed());
        this.state = model.newState();

        this.generatedTokens = new int[config.maxNewTokens()];
        this.pendingText = new int[config.maxNewTokens()];
    }

    /**
     * Generates one assistant response.
     *
     * Previous conversation state is retained.
     * Only the new user turn is encoded and processed.
     */
    public synchronized String generate(String userMessage) {

        Objects.requireNonNull(userMessage, "userMessage");

        if (userMessage.isBlank()) {
            throw new IllegalArgumentException(
                    "userMessage must not be blank"
            );
        }

        // Encode only the new user turn using the training encoder.
        EncodedSequence userSequence = encodeUserTurn(userMessage);

        for (int tokenId : userSequence.tokenIds()) {
            feed(tokenId);
        }

        // Begin assistant turn and its first message event.
        feed(SpecialTokens.TURN_ASSISTANT_START_ID);
        feed(SpecialTokens.MESSAGE_START_ID);

        ensureGenerationBuffers(nextLogits.length);

        Arrays.fill(repeatedTokens, false);

        int generatedCount = 0;

        boolean messageEnded = false;

        for (int i = 0; i < config.maxNewTokens(); i++) {

            int tokenId = sampleNextToken();

            feed(tokenId);

            if (tokenId == SpecialTokens.MESSAGE_END_ID) {
                messageEnded = true;
                break;
            }

            generatedTokens[generatedCount++] = tokenId;

            if (!SpecialTokens.isSpecialToken(tokenId)) {
                repeatedTokens[tokenId] = true;
            }
        }

        // Close the message if the token limit was reached.
        if (!messageEnded) {
            feed(SpecialTokens.MESSAGE_END_ID);
        }

        // Close the assistant turn.
        feed(SpecialTokens.TURN_ASSISTANT_END_ID);

        completedTurns++;

        return decodeAssistantMessage(generatedTokens, generatedCount);
    }

    private EncodedSequence encodeUserTurn(String message) {

        List<TrainingData.Content> contents = new ArrayList<>();

        String[] lines = message.split("\\R", -1);

        for (int i = 0; i < lines.length; i++) {

            if (!lines[i].isEmpty()) {
                contents.add(
                        new TrainingData.Content(
                                "text",
                                lines[i],
                                false
                        )
                );
            }

            if (i < lines.length - 1) {
                contents.add(
                        new TrainingData.Content(
                                "line_break",
                                null,
                                false
                        )
                );
            }
        }

        TrainingData.Event event = new TrainingData.Event(
                "message",
                false,
                contents
        );

        TrainingData.Turn userTurn = new TrainingData.Turn(
                "user",
                false,
                List.of(event)
        );

        TrainingData.Conversation conversation =
                new TrainingData.Conversation(
                        List.of(userTurn)
                );

        return encoder.encode(conversation);
    }

    private void feed(int tokenId) {
        nextLogits = model.forward(tokenId, state);
    }

    /**
     * Top-K + Top-P sampling with temperature and repetition penalty.
     */
    private int sampleNextToken() {

        int heapSize = 0;
        int topK = candidateTokenIds.length;

        // Top-K min-heap construction
        for (int tokenId = 0;
             tokenId < nextLogits.length;
             tokenId++) {

            if (!model.isOutputTokenAllowed(tokenId)) {
                continue;
            }

            if (!isAllowedGenerationToken(tokenId)) {
                continue;
            }

            double score = nextLogits[tokenId];

            if (!Double.isFinite(score)) {
                continue;
            }

            if (repeatedTokens[tokenId]) {
                score = score >= 0.0
                        ? score / config.repetitionPenalty()
                        : score * config.repetitionPenalty();
            }

            if (!Double.isFinite(score)) {
                continue;
            }

            if (heapSize < topK) {

                candidateTokenIds[heapSize] = tokenId;
                candidateScores[heapSize] = score;

                siftUpMinHeap(heapSize);
                heapSize++;

            } else if (score > candidateScores[0]) {

                candidateTokenIds[0] = tokenId;
                candidateScores[0] = score;

                siftDownMinHeap(0, heapSize);
            }
        }

        if (heapSize == 0) {
            throw new IllegalStateException(
                    "No valid generation token is available"
            );
        }

        // Sort the min-heap into descending score order.
        for (int end = heapSize - 1; end > 0; end--) {

            swapCandidates(0, end);

            siftDownMinHeap(0, end);
        }

        // Temperature = 0 means greedy generation.
        if (config.temperature() == 0.0) {
            return candidateTokenIds[0];
        }

        double temperature = config.temperature();
        double maximum = candidateScores[0];

        double totalWeight = 0.0;

        for (int i = 0; i < heapSize; i++) {

            double weight = Math.exp(
                    (candidateScores[i] - maximum) / temperature
            );

            samplingWeights[i] = weight;
            totalWeight += weight;
        }

        if (!(totalWeight > 0.0)
                || !Double.isFinite(totalWeight)) {

            throw new IllegalStateException(
                    "Sampling normalization failed"
            );
        }

        // Nucleus sampling.
        double cumulative = 0.0;
        int nucleusSize = 0;

        do {
            cumulative += samplingWeights[nucleusSize];
            nucleusSize++;

        } while (
                nucleusSize < heapSize
                        && cumulative / totalWeight < config.topP()
        );

        double nucleusWeight = 0.0;

        for (int i = 0; i < nucleusSize; i++) {
            nucleusWeight += samplingWeights[i];
        }

        double randomValue =
                random.nextDouble() * nucleusWeight;

        for (int i = 0; i < nucleusSize; i++) {

            randomValue -= samplingWeights[i];

            if (randomValue <= 0.0) {
                return candidateTokenIds[i];
            }
        }

        return candidateTokenIds[nucleusSize - 1];
    }

    /**
     * This initial chat implementation generates normal text messages.
     * Tool-control tokens are reserved for the later tool execution layer.
     */
    private static boolean isAllowedGenerationToken(int tokenId) {

        if (!SpecialTokens.isSpecialToken(tokenId)) {
            return true;
        }

        return tokenId == SpecialTokens.MESSAGE_END_ID
                || tokenId == SpecialTokens.LINE_BREAK_ID
                || tokenId == SpecialTokens.DRAFT_START_ID
                || tokenId == SpecialTokens.DRAFT_END_ID
                || tokenId == SpecialTokens.DRAFT_PUSH_ID;
    }

    /**
     * Extracts the latest committed draft when draft_push is present.
     */
    private String decodeAssistantMessage(
            int[] tokenIds,
            int tokenCount
    ) {

        StringBuilder plainText = new StringBuilder();
        StringBuilder draftText = new StringBuilder();
        StringBuilder committedDraft = new StringBuilder();

        int pendingCount = 0;

        boolean insideDraft = false;
        boolean draftClosed = false;
        boolean hasCommittedDraft = false;

        for (int index = 0; index < tokenCount; index++) {

            int tokenId = tokenIds[index];

            if (tokenId == SpecialTokens.DRAFT_START_ID) {

                pendingCount = flushText(
                        pendingText,
                        pendingCount,
                        insideDraft ? draftText : plainText
                );

                draftText.setLength(0);
                insideDraft = true;
                draftClosed = false;

                continue;
            }

            if (tokenId == SpecialTokens.DRAFT_END_ID) {

                pendingCount = flushText(
                        pendingText,
                        pendingCount,
                        draftText
                );

                insideDraft = false;
                draftClosed = true;

                continue;
            }

            if (tokenId == SpecialTokens.DRAFT_PUSH_ID) {

                pendingCount = flushText(
                        pendingText,
                        pendingCount,
                        insideDraft ? draftText : plainText
                );

                if (draftClosed) {
                    committedDraft.setLength(0);
                    committedDraft.append(draftText);

                    hasCommittedDraft = true;
                    draftClosed = false;
                }

                continue;
            }

            if (tokenId == SpecialTokens.LINE_BREAK_ID) {

                pendingCount = flushText(
                        pendingText,
                        pendingCount,
                        insideDraft ? draftText : plainText
                );

                if (insideDraft) {
                    draftText.append('\n');
                } else {
                    plainText.append('\n');
                }

                continue;
            }

            if (SpecialTokens.isSpecialToken(tokenId)) {
                continue;
            }

            pendingText[pendingCount++] = tokenId;
        }

        flushText(
                pendingText,
                pendingCount,
                insideDraft ? draftText : plainText
        );

        return hasCommittedDraft
                ? committedDraft.toString()
                : plainText.toString();
    }

    private int flushText(
            int[] tokenBuffer,
            int tokenCount,
            StringBuilder destination
    ) {
        if (tokenCount == 0) {
            return 0;
        }

        int[] ids = Arrays.copyOf(tokenBuffer, tokenCount);

        destination.append(
                tokenizer.decodeTextLenient(ids)
        );

        return 0;
    }


    /**
     * Clears the recurrent state and starts a new conversation.
     */
    public synchronized void reset() {
        state.reset();
        nextLogits = null;
        completedTurns = 0;
    }

    public synchronized long getCompletedTurns() {
        return completedTurns;
    }

    private void ensureGenerationBuffers(int vocabSize) {

        int topK = Math.min(config.topK(), vocabSize);

        if (topK <= 0) {
            throw new IllegalStateException("Invalid Top-K size");
        }

        if (candidateTokenIds == null
                || candidateTokenIds.length != topK) {

            candidateTokenIds = new int[topK];
            candidateScores = new double[topK];
            samplingWeights = new double[topK];
        }

        if (repeatedTokens == null
                || repeatedTokens.length != vocabSize) {

            repeatedTokens = new boolean[vocabSize];
        }
    }

    private void siftUpMinHeap(int index) {

        while (index > 0) {

            int parent = (index - 1) >>> 1;

            if (candidateScores[parent] <= candidateScores[index]) {
                break;
            }

            swapCandidates(parent, index);
            index = parent;
        }
    }

    private void siftDownMinHeap(int index, int heapSize) {

        while (true) {

            int left = index * 2 + 1;

            if (left >= heapSize) {
                break;
            }

            int smallest = left;
            int right = left + 1;

            if (right < heapSize
                    && candidateScores[right] < candidateScores[left]) {
                smallest = right;
            }

            if (candidateScores[index] <= candidateScores[smallest]) {
                break;
            }

            swapCandidates(index, smallest);
            index = smallest;
        }
    }

    private void swapCandidates(int a, int b) {

        int tokenId = candidateTokenIds[a];
        candidateTokenIds[a] = candidateTokenIds[b];
        candidateTokenIds[b] = tokenId;

        double score = candidateScores[a];
        candidateScores[a] = candidateScores[b];
        candidateScores[b] = score;
    }
}