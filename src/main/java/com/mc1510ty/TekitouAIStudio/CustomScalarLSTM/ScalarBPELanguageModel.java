package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;


import com.mc1510ty.TekitouAIStudio.tokenizer.ByteLevelBPE;
import com.mc1510ty.TekitouAIStudio.tokenizer.ByteLevelBPEIO;
import com.mc1510ty.TekitouAIStudio.tokenizer.training.BPETrainer;
import com.mc1510ty.TekitouAIStudio.tokenizer.training.BPETrainingConfig;
import com.mc1510ty.TekitouAIStudio.tokenizer.training.BPETrainingResult;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Random;

/**
 * Connects the existing Byte-Level BPE tokenizer to ScalarLanguageModel.
 * BPE training and language-model training are intentionally separate steps.
 */
public final class ScalarBPELanguageModel {

    private final ByteLevelBPE tokenizer;
    private final ScalarLanguageModel model;
    private final int mergeCount;

    private ScalarBPELanguageModel(
            ByteLevelBPE tokenizer,
            int embeddingSize,
            int hiddenSize,
            long seed,
            int mergeCount
    ) {
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
        boolean[] outputTokenAllowed =
                new boolean[tokenizer.vocabSize()];

        for (int tokenId = 0;
             tokenId < outputTokenAllowed.length;
             tokenId++) {

            outputTokenAllowed[tokenId] =
                    !tokenizer.isSpecialTokenId(tokenId);
        }

        this.model = new ScalarLanguageModel(
                tokenizer.vocabSize(),
                embeddingSize,
                hiddenSize,
                seed,
                outputTokenAllowed
        );
        this.mergeCount = mergeCount;
    }

    /**
     * Learns a Byte-Level BPE vocabulary from ordinary text strings and
     * creates a language model whose vocabulary matches the trained tokenizer.
     */
    public static ScalarBPELanguageModel trainTokenizer(
            List<String> trainingTexts,
            BPETrainingConfig bpeConfig,
            int embeddingSize,
            int hiddenSize,
            long seed
    ) {
        Objects.requireNonNull(trainingTexts, "trainingTexts");
        Objects.requireNonNull(bpeConfig, "bpeConfig");

        if (trainingTexts.isEmpty()) {
            throw new IllegalArgumentException("trainingTexts must not be empty");
        }

        // An empty-merge tokenizer maps UTF-8 text to the initial byte tokens.
        ByteLevelBPE initialTokenizer = new ByteLevelBPE();
        List<int[]> byteSequences = encodeTexts(initialTokenizer, trainingTexts);

        boolean hasPair = false;
        for (int[] sequence : byteSequences) {
            if (sequence.length >= 2) {
                hasPair = true;
                break;
            }
        }
        if (!hasPair) {
            throw new IllegalArgumentException(
                    "At least one training text must contain two or more bytes"
            );
        }

        BPETrainingResult result = new BPETrainer(bpeConfig).train(byteSequences);
        ByteLevelBPE trainedTokenizer = new ByteLevelBPE(
                result.vocabulary().getMergeRules()
        );

        return new ScalarBPELanguageModel(
                trainedTokenizer,
                embeddingSize,
                hiddenSize,
                seed,
                result.completedMergeCount()
        );
    }

    /** Loads an already-trained tokenizer and creates a fresh language model. */
    public static ScalarBPELanguageModel loadTokenizer(
            Path tokenizerPath,
            int embeddingSize,
            int hiddenSize,
            long seed
    ) throws IOException {
        ByteLevelBPE tokenizer = ByteLevelBPEIO.load(tokenizerPath);
        return new ScalarBPELanguageModel(
                tokenizer,
                embeddingSize,
                hiddenSize,
                seed,
                tokenizer.getMergeRules().size()
        );
    }

    public void saveTokenizer(Path destination) throws IOException {
        ByteLevelBPEIO.save(tokenizer, destination);
    }

    public int[] encode(String text) {
        return tokenizer.encodeText(text);
    }

    public String decode(int[] tokenIds) {
        return tokenizer.decodeText(tokenIds);
    }

    /** Trains one text as an independent next-token sequence. */
    public double trainText(
            String text,
            double learningRate,
            double maxGradientNorm
    ) {
        int[] tokenIds = tokenizer.encodeText(
                Objects.requireNonNull(text, "text")
        );
        return model.trainTokens(tokenIds, learningRate, maxGradientNorm);
    }

    /**
     * Trains on a collection of independent text sequences.
     * The sequences are shuffled between epochs and each sequence starts
     * with a fresh recurrent state.
     *
     * @return token-weighted mean training loss for each epoch
     */
    public double[] trainCorpus(
            List<String> trainingTexts,
            int epochs,
            double learningRate,
            double maxGradientNorm,
            long shuffleSeed
    ) {
        Objects.requireNonNull(trainingTexts, "trainingTexts");
        if (epochs <= 0) {
            throw new IllegalArgumentException("epochs must be positive");
        }
        if (trainingTexts.isEmpty()) {
            throw new IllegalArgumentException("trainingTexts must not be empty");
        }

        List<int[]> sequences = encodeTexts(tokenizer, trainingTexts);
        sequences.removeIf(sequence -> sequence.length < 2);
        if (sequences.isEmpty()) {
            throw new IllegalArgumentException(
                    "No training text produced at least two tokens"
            );
        }

        Random random = new Random(shuffleSeed);
        double[] epochLosses = new double[epochs];

        for (int epoch = 0; epoch < epochs; epoch++) {
            List<int[]> order = new ArrayList<>(sequences);
            Collections.shuffle(order, random);

            double weightedLoss = 0.0;
            long targetTokenCount = 0;

            for (int[] sequence : order) {
                double sequenceLoss = model.trainTokens(
                        sequence,
                        learningRate,
                        maxGradientNorm
                );
                int targets = sequence.length - 1;
                weightedLoss += sequenceLoss * targets;
                targetTokenCount += targets;
            }

            epochLosses[epoch] = weightedLoss / targetTokenCount;
        }

        return epochLosses;
    }

    /** Computes token-weighted mean next-token loss without updating weights. */
    public double evaluateLoss(List<String> texts) {
        Objects.requireNonNull(texts, "texts");

        double weightedLoss = 0.0;
        long targetTokenCount = 0;

        for (String text : texts) {
            int[] tokenIds = tokenizer.encodeText(
                    Objects.requireNonNull(text, "text")
            );
            if (tokenIds.length < 2) {
                continue;
            }

            int targets = tokenIds.length - 1;
            weightedLoss += model.lossTokens(tokenIds) * targets;
            targetTokenCount += targets;
        }

        if (targetTokenCount == 0) {
            throw new IllegalArgumentException(
                    "No evaluation text produced at least two tokens"
            );
        }

        return weightedLoss / targetTokenCount;
    }

    /**
     * Greedy text generation. Special-token IDs are excluded because this
     * first text-only path does not yet define BOS/EOS handling.
     * Malformed UTF-8 bytes are replaced during decoding rather than failing.
     */
    public String generateText(String prompt, int maxNewTokens) {
        Objects.requireNonNull(prompt, "prompt");
        if (maxNewTokens < 0) {
            throw new IllegalArgumentException("maxNewTokens must not be negative");
        }

        int[] promptTokens = tokenizer.encodeText(prompt);
        if (promptTokens.length == 0) {
            throw new IllegalArgumentException("prompt must not be empty");
        }

        ScalarLanguageModel.State state = model.newState();
        double[] logits = null;
        for (int tokenId : promptTokens) {
            logits = model.forward(tokenId, state);
        }

        int[] generated = new int[maxNewTokens];
        for (int i = 0; i < maxNewTokens; i++) {
            int nextToken = argmaxNonSpecial(logits);
            generated[i] = nextToken;
            logits = model.forward(nextToken, state);
        }

        return tokenizer.decodeTextLenient(generated);
    }

    public ByteLevelBPE getTokenizer() {
        return tokenizer;
    }

    public ScalarLanguageModel getModel() {
        return model;
    }

    public int getVocabularySize() {
        return tokenizer.vocabSize();
    }

    public int getMergeCount() {
        return mergeCount;
    }

    /** Runs a small Japanese/Java BPE-to-language-model integration test. */
    public static void runSelfTest() {
        List<String> corpus = List.of(
                "こんにちは。今日は何をしていますか？",
                "こんにちは！今日はJavaでプログラムを書いています。",
                "Javaではクラスとメソッドを使って処理を構成します。",
                "sLSTMは過去の状態を次の計算に引き継ぎます。",
                "私はTekitouAIStudioという言語モデルを開発しています。",
                "public class HelloWorld { public static void main(String[] args) { System.out.println(\"Hello, World!\"); } }",
                "変数には名前と値があり、メソッドから参照できます。",
                "日本語の会話とJavaコードを生成できるモデルを目指します。"
        );

        int workers = Math.max(
                1,
                Math.min(4, Runtime.getRuntime().availableProcessors())
        );
        BPETrainingConfig bpeConfig = new BPETrainingConfig(
                512,
                2,
                workers
        );

        ScalarBPELanguageModel languageModel = trainTokenizer(
                corpus,
                bpeConfig,
                64,
                128,
                1510L
        );

        String roundTripSource = corpus.get(0);
        String roundTrip = languageModel.decode(
                languageModel.encode(roundTripSource)
        );
        if (!roundTripSource.equals(roundTrip)) {
            throw new IllegalStateException("BPE encode/decode round-trip failed");
        }

        double initialLoss = languageModel.evaluateLoss(corpus);
        double[] epochLosses = languageModel.trainCorpus(
                corpus,
                700,
                0.2,
                1.0,
                1510L
        );
        double finalLoss = languageModel.evaluateLoss(corpus);

        System.out.println("=== sLSTM + Byte-Level BPE Test ===");
        System.out.println("Vocabulary Size: " + languageModel.getVocabularySize());
        System.out.println("BPE Merge Count: " + languageModel.getMergeCount());
        System.out.println("Training Texts: " + corpus.size());
        System.out.printf("Initial Loss: %.6f%n", initialLoss);
        System.out.printf("Last Epoch Loss: %.6f%n", epochLosses[epochLosses.length - 1]);
        System.out.printf("Final Loss: %.6f%n", finalLoss);
        System.out.println("BPE Round Trip: OK");
        System.out.println("Generated Text: " + languageModel.generateText("こんにちは。", 40));
        System.out.println("sLSTM + Byte-Level BPE Test Completed.");
    }

    private int argmaxNonSpecial(double[] logits) {
        int bestToken = -1;
        double bestValue = Double.NEGATIVE_INFINITY;

        for (int tokenId = 0; tokenId < logits.length; tokenId++) {
            if (tokenizer.isSpecialTokenId(tokenId)) {
                continue;
            }
            if (logits[tokenId] > bestValue) {
                bestValue = logits[tokenId];
                bestToken = tokenId;
            }
        }

        if (bestToken < 0) {
            throw new IllegalStateException("No ordinary token is available for generation");
        }
        return bestToken;
    }

    private static List<int[]> encodeTexts(
            ByteLevelBPE tokenizer,
            List<String> texts
    ) {
        List<int[]> sequences = new ArrayList<>(texts.size());
        for (int i = 0; i < texts.size(); i++) {
            String text = Objects.requireNonNull(
                    texts.get(i),
                    "trainingTexts[" + i + "]"
            );
            int[] tokens = tokenizer.encodeText(text);
            if (tokens.length > 0) {
                sequences.add(tokens);
            }
        }
        if (sequences.isEmpty()) {
            throw new IllegalArgumentException("No non-empty text sequences were supplied");
        }
        return sequences;
    }
}
