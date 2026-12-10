package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import com.mc1510ty.TekitouAIStudio.tokenizer.ByteLevelBPE;
import com.mc1510ty.TekitouAIStudio.tokenizer.SpecialTokens;
import com.mc1510ty.TekitouAIStudio.training.data.TrainingData;
import com.mc1510ty.TekitouAIStudio.training.encoding.ConversationTokenEncoder;
import com.mc1510ty.TekitouAIStudio.training.encoding.EncodedSequence;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.Set;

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

        List<Integer> generated = new ArrayList<>(
                config.maxNewTokens()
        );

        Set<Integer> repeatedTokens = new HashSet<>();

        boolean messageEnded = false;

        for (int i = 0; i < config.maxNewTokens(); i++) {

            int tokenId = sampleNextToken(repeatedTokens);

            // Process the generated token before checking termination.
            feed(tokenId);

            if (tokenId == SpecialTokens.MESSAGE_END_ID) {
                messageEnded = true;
                break;
            }

            generated.add(tokenId);

            if (!SpecialTokens.isSpecialToken(tokenId)) {
                repeatedTokens.add(tokenId);
            }
        }

        // Close the message if the token limit was reached.
        if (!messageEnded) {
            feed(SpecialTokens.MESSAGE_END_ID);
        }

        // Close the assistant turn.
        feed(SpecialTokens.TURN_ASSISTANT_END_ID);

        completedTurns++;

        return decodeAssistantMessage(generated);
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
    private int sampleNextToken(Set<Integer> repeatedTokens) {

        PriorityQueue<Candidate> candidates =
                new PriorityQueue<>(
                        Comparator.comparingDouble(Candidate::score)
                );

        int topK = config.topK();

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

            if (repeatedTokens.contains(tokenId)) {
                score = score >= 0.0
                        ? score / config.repetitionPenalty()
                        : score * config.repetitionPenalty();
            }

            Candidate candidate = new Candidate(tokenId, score);

            if (candidates.size() < topK) {
                candidates.add(candidate);
            } else if (score > candidates.peek().score()) {
                candidates.poll();
                candidates.add(candidate);
            }
        }

        if (candidates.isEmpty()) {
            throw new IllegalStateException(
                    "No valid generation token is available"
            );
        }

        List<Candidate> ordered = new ArrayList<>(candidates);

        ordered.sort(
                Comparator.comparingDouble(Candidate::score).reversed()
        );

        // Temperature = 0 means greedy generation.
        if (config.temperature() == 0.0) {
            return ordered.getFirst().tokenId();
        }

        double temperature = config.temperature();
        double maximum = ordered.getFirst().score();

        double[] weights = new double[ordered.size()];
        double totalWeight = 0.0;

        for (int i = 0; i < ordered.size(); i++) {
            weights[i] = Math.exp(
                    (ordered.get(i).score() - maximum) / temperature
            );

            totalWeight += weights[i];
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
            cumulative += weights[nucleusSize];
            nucleusSize++;
        } while (
                nucleusSize < weights.length
                        && cumulative / totalWeight < config.topP()
        );

        double nucleusWeight = 0.0;

        for (int i = 0; i < nucleusSize; i++) {
            nucleusWeight += weights[i];
        }

        double randomValue =
                random.nextDouble() * nucleusWeight;

        for (int i = 0; i < nucleusSize; i++) {
            randomValue -= weights[i];

            if (randomValue <= 0.0) {
                return ordered.get(i).tokenId();
            }
        }

        return ordered.get(nucleusSize - 1).tokenId();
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
    private String decodeAssistantMessage(List<Integer> tokenIds) {

        StringBuilder plainText = new StringBuilder();
        StringBuilder draftText = new StringBuilder();
        StringBuilder committedDraft = new StringBuilder();

        List<Integer> pendingText = new ArrayList<>();

        boolean insideDraft = false;
        boolean draftClosed = false;
        boolean hasCommittedDraft = false;

        for (int tokenId : tokenIds) {

            if (tokenId == SpecialTokens.DRAFT_START_ID) {

                flushText(
                        pendingText,
                        insideDraft ? draftText : plainText
                );

                draftText.setLength(0);
                insideDraft = true;
                draftClosed = false;

                continue;
            }

            if (tokenId == SpecialTokens.DRAFT_END_ID) {

                flushText(pendingText, draftText);

                insideDraft = false;
                draftClosed = true;

                continue;
            }

            if (tokenId == SpecialTokens.DRAFT_PUSH_ID) {

                flushText(
                        pendingText,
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

                flushText(
                        pendingText,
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

            pendingText.add(tokenId);
        }

        flushText(
                pendingText,
                insideDraft ? draftText : plainText
        );

        return hasCommittedDraft
                ? committedDraft.toString()
                : plainText.toString();
    }

    private void flushText(
            List<Integer> tokenBuffer,
            StringBuilder destination
    ) {
        if (tokenBuffer.isEmpty()) {
            return;
        }

        int[] ids = new int[tokenBuffer.size()];

        for (int i = 0; i < ids.length; i++) {
            ids[i] = tokenBuffer.get(i);
        }

        destination.append(
                tokenizer.decodeTextLenient(ids)
        );

        tokenBuffer.clear();
    }

    private record Candidate(
            int tokenId,
            double score
    ) {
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
}