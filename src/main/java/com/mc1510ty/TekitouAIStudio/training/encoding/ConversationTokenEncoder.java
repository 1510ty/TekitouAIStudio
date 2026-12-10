package com.mc1510ty.TekitouAIStudio.training.encoding;

import com.mc1510ty.TekitouAIStudio.tokenizer.ByteLevelBPE;
import com.mc1510ty.TekitouAIStudio.tokenizer.SpecialTokens;
import com.mc1510ty.TekitouAIStudio.training.data.TrainingData;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Converts structured training data into token sequences.
 *
 * Ordinary text is encoded using Byte-Level BPE.
 * Structural elements are represented by Special Token IDs.
 *
 * lossMask[i] indicates whether tokenIds[i] is a training target.
 * During next-token training, the mask for target position t + 1 is used.
 */
public final class ConversationTokenEncoder {

    private final ByteLevelBPE tokenizer;

    public ConversationTokenEncoder(ByteLevelBPE tokenizer) {
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
    }

    /**
     * Encodes one conversation as a single sequence.
     */
    public EncodedSequence encode(TrainingData.Conversation conversation) {
        Objects.requireNonNull(conversation, "conversation");

        SequenceBuilder output = new SequenceBuilder();

        for (TrainingData.Turn turn : conversation.turns()) {
            encodeTurn(turn, output);
        }

        return output.build();
    }

    /**
     * Encodes one document.
     * Documents do not have conversation-specific boundary tokens.
     */
    public EncodedSequence encode(TrainingData.Document document) {
        Objects.requireNonNull(document, "document");

        SequenceBuilder output = new SequenceBuilder();
        boolean loss = document.effectiveLoss();

        encodeContents(document.content(), loss, output);

        return output.build();
    }

    /**
     * Encodes either supported TrainingData type.
     */
    public EncodedSequence encode(TrainingData data) {
        Objects.requireNonNull(data, "data");

        if (data instanceof TrainingData.Conversation conversation) {
            return encode(conversation);
        }

        if (data instanceof TrainingData.Document document) {
            return encode(document);
        }

        throw new IllegalArgumentException(
                "Unsupported TrainingData type: " + data.getClass().getName()
        );
    }

    private void encodeTurn(
            TrainingData.Turn turn,
            SequenceBuilder output
    ) {
        boolean loss = turn.effectiveLoss();

        int startToken;
        int endToken;

        switch (turn.role()) {
            case "user" -> {
                startToken = SpecialTokens.TURN_USER_START_ID;
                endToken = SpecialTokens.TURN_USER_END_ID;
            }

            case "assistant" -> {
                startToken = SpecialTokens.TURN_ASSISTANT_START_ID;
                endToken = SpecialTokens.TURN_ASSISTANT_END_ID;
            }

            default -> throw new IllegalArgumentException(
                    "Unsupported conversation role: " + turn.role()
            );
        }

        output.appendSpecial(startToken, loss);

        for (TrainingData.Event event : turn.events()) {
            encodeEvent(event, loss, output);
        }

        output.appendSpecial(endToken, loss);
    }

    private void encodeEvent(
            TrainingData.Event event,
            boolean inheritedLoss,
            SequenceBuilder output
    ) {
        boolean loss = event.effectiveLoss(inheritedLoss);

        switch (event.type()) {

            case "message" -> {
                output.appendSpecial(SpecialTokens.MESSAGE_START_ID, loss);
                encodeContents(event.content(), loss, output);
                output.appendSpecial(SpecialTokens.MESSAGE_END_ID, loss);
            }

            case "search" -> {
                output.appendSpecial(SpecialTokens.SEARCH_START_ID, loss);
                encodeContents(event.content(), loss, output);
                output.appendSpecial(SpecialTokens.SEARCH_END_ID, loss);
            }

            case "search_result" -> {
                output.appendSpecial(SpecialTokens.TURN_SEARCH_START_ID, loss);
                output.appendSpecial(SpecialTokens.MESSAGE_START_ID, loss);

                encodeContents(event.content(), loss, output);

                output.appendSpecial(SpecialTokens.MESSAGE_END_ID, loss);
                output.appendSpecial(SpecialTokens.TURN_SEARCH_END_ID, loss);
            }

            case "console" -> {
                output.appendSpecial(SpecialTokens.CONSOLE_START_ID, loss);
                encodeContents(event.content(), loss, output);
                output.appendSpecial(SpecialTokens.CONSOLE_END_ID, loss);
            }

            case "console_result" -> {
                output.appendSpecial(SpecialTokens.TURN_CONSOLE_START_ID, loss);
                output.appendSpecial(SpecialTokens.MESSAGE_START_ID, loss);

                encodeContents(event.content(), loss, output);

                output.appendSpecial(SpecialTokens.MESSAGE_END_ID, loss);
                output.appendSpecial(SpecialTokens.TURN_CONSOLE_END_ID, loss);
            }

            default -> throw new IllegalArgumentException(
                    "Unsupported conversation event type: " + event.type()
            );
        }
    }

    private void encodeContents(
            List<TrainingData.Content> contents,
            boolean inheritedLoss,
            SequenceBuilder output
    ) {
        for (TrainingData.Content content : contents) {
            encodeContent(content, inheritedLoss, output);
        }
    }

    private void encodeContent(
            TrainingData.Content content,
            boolean inheritedLoss,
            SequenceBuilder output
    ) {
        boolean loss = content.effectiveLoss(inheritedLoss);

        switch (content.type()) {

            case "text" -> output.appendText(content.value(), loss);

            case "line_break" ->
                    output.appendSpecial(SpecialTokens.LINE_BREAK_ID, loss);

            case "draft" -> {
                output.appendSpecial(SpecialTokens.DRAFT_START_ID, loss);

                encodeContents(content.content(), loss, output);

                output.appendSpecial(SpecialTokens.DRAFT_END_ID, loss);
            }

            case "draft_push" ->
                    output.appendSpecial(SpecialTokens.DRAFT_PUSH_ID, loss);

            default -> throw new IllegalArgumentException(
                    "Unsupported content type: " + content.type()
            );
        }
    }

    /**
     * Builds token IDs and their corresponding Loss Mask.
     */
    private final class SequenceBuilder {

        private int[] tokenIds = new int[128];
        private boolean[] lossMask = new boolean[128];

        private int size;

        void appendText(String text, boolean loss) {
            int[] encoded = tokenizer.encodeText(text);

            ensureCapacity(encoded.length);

            for (int tokenId : encoded) {
                tokenIds[size] = tokenId;
                lossMask[size] = loss;
                size++;
            }
        }

        void appendSpecial(int tokenId, boolean loss) {
            if (!tokenizer.isSpecialTokenId(tokenId)) {
                throw new IllegalArgumentException(
                        "Not a Special Token ID: " + tokenId
                );
            }

            ensureCapacity(1);

            tokenIds[size] = tokenId;
            lossMask[size] = loss;
            size++;
        }

        EncodedSequence build() {
            return new EncodedSequence(
                    Arrays.copyOf(tokenIds, size),
                    Arrays.copyOf(lossMask, size)
            );
        }

        private void ensureCapacity(int additional) {
            int required = Math.addExact(size, additional);

            if (required <= tokenIds.length) {
                return;
            }

            int newCapacity = Math.max(
                    required,
                    Math.max(128, tokenIds.length * 2)
            );

            tokenIds = Arrays.copyOf(tokenIds, newCapacity);
            lossMask = Arrays.copyOf(lossMask, newCapacity);
        }
    }
}