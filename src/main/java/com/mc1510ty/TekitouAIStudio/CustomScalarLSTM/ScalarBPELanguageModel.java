package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;


import com.mc1510ty.TekitouAIStudio.ModelCheckpointIO;
import com.mc1510ty.TekitouAIStudio.model.NewLanguageModelConfig;
import com.mc1510ty.TekitouAIStudio.tokenizer.ByteLevelBPE;
import com.mc1510ty.TekitouAIStudio.tokenizer.ByteLevelBPEIO;
import com.mc1510ty.TekitouAIStudio.tokenizer.training.BPETrainer;
import com.mc1510ty.TekitouAIStudio.tokenizer.training.BPETrainingConfig;
import com.mc1510ty.TekitouAIStudio.tokenizer.training.BPETrainingResult;
import com.mc1510ty.TekitouAIStudio.training.data.TrainingData;
import com.mc1510ty.TekitouAIStudio.training.data.TrainingDataset;
import com.mc1510ty.TekitouAIStudio.training.encoding.ConversationTokenEncoder;
import com.mc1510ty.TekitouAIStudio.training.encoding.EncodedSequence;
import com.mc1510ty.TekitouAIStudio.model.LayerType;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Random;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Connects the existing Byte-Level BPE tokenizer to ScalarLanguageModel.
 * BPE training and language-model training are intentionally separate steps.
 */
public final class ScalarBPELanguageModel {

    private final ByteLevelBPE tokenizer;
    private final ScalarLanguageModel model;
    private final int mergeCount;

    private final ConversationTokenEncoder trainingDataEncoder;

    private final AtomicBoolean stopRequested = new AtomicBoolean(false);

    private volatile TrainingProgress trainingProgress =
            new TrainingProgress(0, ModelCheckpointIO.DatasetPhase.PRETRAINING, 0);

    private volatile double currentLearningRate = Double.NaN;


    private ScalarBPELanguageModel(
            ByteLevelBPE tokenizer,
            ScalarBPEModelConfig config,
            int mergeCount
    ) {
        this(
                tokenizer,
                new ModelSettings(
                        config.embeddingSize(),
                        config.hiddenSize(),
                        Collections.nCopies(
                                config.layerCount(),
                                LayerType.SCALAR_LSTM
                        ),
                        config.modelSeed(),
                        config.adamWeightDecay(),
                        config.adamBeta1(),
                        config.adamBeta2(),
                        config.adamEpsilon()
                ),
                mergeCount
        );
    }

    private ScalarBPELanguageModel(
            ByteLevelBPE tokenizer,
            NewLanguageModelConfig config,
            int mergeCount
    ) {
        Objects.requireNonNull(config, "config");

        this.tokenizer = Objects.requireNonNull(
                tokenizer,
                "tokenizer"
        );

        this.model = new ScalarLanguageModel(
                tokenizer.vocabSize(),
                config.embeddingSize(),
                config.hiddenSize(),
                config.layerTypes(),
                config.modelSeed(),
                config.trainingConfig().adamWeightDecay(),
                config.trainingConfig().adamBeta1(),
                config.trainingConfig().adamBeta2(),
                config.trainingConfig().adamEpsilon(),
                null
        );

        this.mergeCount = mergeCount;
        this.trainingDataEncoder =
                new ConversationTokenEncoder(tokenizer);
    }

    private ScalarBPELanguageModel(
            ByteLevelBPE tokenizer,
            ModelSettings settings,
            int mergeCount
    ) {
        this.tokenizer = Objects.requireNonNull(
                tokenizer,
                "tokenizer"
        );

        this.model = new ScalarLanguageModel(
                tokenizer.vocabSize(),
                settings.embeddingSize(),
                settings.hiddenSize(),
                settings.layerTypes(),
                settings.modelSeed(),
                settings.adamWeightDecay(),
                settings.adamBeta1(),
                settings.adamBeta2(),
                settings.adamEpsilon(),
                null
        );

        this.mergeCount = mergeCount;
        this.trainingDataEncoder =
                new ConversationTokenEncoder(tokenizer);
    }

    private record ModelSettings(
            int embeddingSize,
            int hiddenSize,
            List<LayerType> layerTypes,
            long modelSeed,
            double adamWeightDecay,
            double adamBeta1,
            double adamBeta2,
            double adamEpsilon
    ) {
    }

    public static ScalarBPELanguageModel trainTokenizer(
            List<String> trainingTexts,
            ScalarBPEModelConfig config
    ) {
        Objects.requireNonNull(trainingTexts, "trainingTexts");
        Objects.requireNonNull(config, "config");

        if (trainingTexts.isEmpty()) {
            throw new IllegalArgumentException("trainingTexts must not be empty");
        }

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

        BPETrainingConfig bpeConfig = config.createBPETrainingConfig();

        BPETrainingResult result =
                new BPETrainer(bpeConfig).train(byteSequences);

        ByteLevelBPE trainedTokenizer = new ByteLevelBPE(
                result.vocabulary().getMergeRules()
        );

        return new ScalarBPELanguageModel(
                trainedTokenizer,
                config,
                result.completedMergeCount()
        );
    }

    public static ScalarBPELanguageModel loadCheckpoint(
            Path checkpointPath,
            NewLanguageModelConfig config
    ) throws IOException {

        Objects.requireNonNull(checkpointPath);
        Objects.requireNonNull(config);

        ModelCheckpointIO.Checkpoint checkpoint =
                ModelCheckpointIO.load(checkpointPath);

        ModelCheckpointIO.Metadata metadata = checkpoint.metadata();

        validateCheckpointConfig(metadata, config);

        ScalarBPELanguageModel result = loadTokenizer(
                Path.of(metadata.tokenizerPath()),
                config
        );

        if (result.tokenizer.vocabSize() != metadata.vocabularySize()) {
            throw new IOException("Checkpoint vocabulary size mismatch");
        }

        result.model.restoreTrainingState(
                checkpoint.optimizerSnapshot()
        );

        ModelCheckpointIO.DatasetPhase phase = metadata.phase();
        long recordsProcessed = metadata.recordsProcessed();

        // 保存時より目標Epoch数が増えていた場合、
        // 完了済みチェックポイントから次のEpochへ進める。
        if (phase == ModelCheckpointIO.DatasetPhase.COMPLETE
                && metadata.epoch() < config.trainingConfig().targetEpochs()) {

            phase = ModelCheckpointIO.DatasetPhase.PRETRAINING;
            recordsProcessed = 0;
        }

        result.trainingProgress = new TrainingProgress(
                metadata.epoch(),
                phase,
                recordsProcessed
        );

        return result;
    }

    private static void validateCheckpointConfig(
            ModelCheckpointIO.Metadata metadata,
            NewLanguageModelConfig config
    ) throws IOException {

        var training = config.trainingConfig();

        if (!metadata.modelName().equals(config.modelName())
                || metadata.embeddingSize() != config.embeddingSize()
                || metadata.hiddenSize() != config.hiddenSize()
                || !metadata.layerTypes().equals(config.layerTypes())
                || metadata.modelSeed() != config.modelSeed()
                || !metadata.pretrainingDataPattern().equals(
                config.pretrainingDataPattern())
                || !metadata.conversationDataPattern().equals(
                config.conversationDataPattern())
                || Double.compare(
                metadata.learningRate(),
                training.learningRate()) != 0
                || Double.compare(
                metadata.maxGradientNorm(),
                training.maxGradientNorm()) != 0
                || metadata.shuffleSeed() != training.shuffleSeed()
                || metadata.batchSize() != training.batchSize()) {

            throw new IOException(
                    "Checkpoint configuration does not match"
            );
        }

        int targetEpochs = training.targetEpochs();

        if (metadata.phase() == ModelCheckpointIO.DatasetPhase.COMPLETE) {
            if (metadata.epoch() > targetEpochs) {
                throw new IOException(
                        "New target epoch count is smaller than checkpoint progress"
                );
            }
        } else if (metadata.epoch() >= targetEpochs) {
            throw new IOException(
                    "New target epoch count is smaller than checkpoint progress"
            );
        }
    }

    private PhaseTrainingResult trainDatasetPhaseResumable(
            NewLanguageModelConfig config,
            Path tokenizerPath,
            Path checkpointPath,
            String pattern,
            TrainingDataset.Type type,
            int epoch,
            ModelCheckpointIO.DatasetPhase phase,
            double maxGradientNorm,
            int workerCount,
            int batchSize
    ) throws IOException {

        double weightedLoss = 0.0;
        long targetCount = 0;

        long recordsToSkip = trainingProgress.recordsProcessed();

        try (
                TrainingDataset dataset = new TrainingDataset(pattern, type);
                ParallelSequenceTrainer trainer =
                        new ParallelSequenceTrainer(model, workerCount)
        ) {

            // 保存済みの位置まで読み飛ばす
            for (long i = 0; i < recordsToSkip; i++) {

                if (stopRequested.getAndSet(false)) {
                    saveTrainingCheckpoint(
                            config,
                            tokenizerPath,
                            checkpointPath
                    );

                    return new PhaseTrainingResult(
                            new DatasetTrainingStats(weightedLoss, targetCount),
                            true
                    );
                }

                if (dataset.readNext() == null) {
                    throw new IOException(
                            "Checkpoint record position exceeds dataset length"
                    );
                }
            }

            while (true) {

                // バッチ開始前の中断確認
                if (stopRequested.getAndSet(false)) {

                    saveTrainingCheckpoint(
                            config,
                            tokenizerPath,
                            checkpointPath
                    );

                    return new PhaseTrainingResult(
                            new DatasetTrainingStats(weightedLoss, targetCount),
                            true
                    );
                }

                // Datasetから一定数だけ読み込む
                List<EncodedSequence> batch =
                        new ArrayList<>(batchSize);

                while (batch.size() < batchSize) {

                    TrainingData data = dataset.readNext();

                    if (data == null) {
                        break;
                    }

                    batch.add(
                            encodeTrainingData(data)
                    );
                }

                if (batch.isEmpty()) {
                    break;
                }

                // Sequence単位で並列学習し、バッチ単位でAdamWを更新
                ParallelSequenceTrainer.BatchResult result =
                        trainer.trainBatch(
                                batch,
                                getLearningRate(),
                                maxGradientNorm
                        );

                if (result.targetCount() > 0) {
                    weightedLoss +=
                            result.meanLoss() * result.targetCount();

                    targetCount = Math.addExact(
                            targetCount,
                            result.targetCount()
                    );
                }

                // 学習対象の有無に関係なく、処理済みレコード数を更新
                trainingProgress = new TrainingProgress(
                        epoch,
                        phase,
                        Math.addExact(
                                trainingProgress.recordsProcessed(),
                                (long) batch.size()
                        )
                );

                // バッチ完了境界で中断
                if (stopRequested.getAndSet(false)) {

                    saveTrainingCheckpoint(
                            config,
                            tokenizerPath,
                            checkpointPath
                    );

                    return new PhaseTrainingResult(
                            new DatasetTrainingStats(weightedLoss, targetCount),
                            true
                    );
                }
            }
        }

        return new PhaseTrainingResult(
                new DatasetTrainingStats(weightedLoss, targetCount),
                false
        );
    }

    private static int countLossTargets(EncodedSequence sequence) {
        boolean[] mask = sequence.lossMask();

        int count = 0;

        for (int i = 1; i < mask.length; i++) {
            if (mask[i]) {
                count++;
            }
        }

        return count;
    }

    private void saveTrainingCheckpoint(
            NewLanguageModelConfig config,
            Path tokenizerPath,
            Path checkpointPath
    ) throws IOException {

        var training = config.trainingConfig();

        ModelCheckpointIO.Metadata metadata = new ModelCheckpointIO.Metadata(
                config.modelName(),
                tokenizer.vocabSize(),
                config.embeddingSize(),
                config.hiddenSize(),
                config.layerTypes(),
                config.modelSeed(),
                tokenizerPath.toAbsolutePath().normalize().toString(),
                config.pretrainingDataPattern(),
                config.conversationDataPattern(),
                training.targetEpochs(),
                getLearningRate(),
                training.maxGradientNorm(),
                training.shuffleSeed(),
                training.trainingWorkerCount(),
                training.batchSize(),
                trainingProgress.epoch(),
                trainingProgress.phase(),
                trainingProgress.recordsProcessed()
        );

        ModelCheckpointIO.save(
                checkpointPath,
                metadata,
                model.snapshotTrainingState()
        );
    }

    /** 学習スレッドに中断を要求する。 */
    public void requestTrainingStop() {
        stopRequested.set(true);
    }

    private TrainingResult currentTrainingResult(
            boolean completed,
            int completedEpochs
    ) {
        return new TrainingResult(
                completed,
                completedEpochs,
                trainingProgress.epoch(),
                trainingProgress.phase(),
                trainingProgress.recordsProcessed()
        );
    }

    private record TrainingProgress(
            int epoch,
            ModelCheckpointIO.DatasetPhase phase,
            long recordsProcessed
    ) {
    }

    private record PhaseTrainingResult(
            DatasetTrainingStats stats,
            boolean stopped
    ) {
    }

    public record TrainingResult(
            boolean completed,
            int completedEpochsThisRun,
            int nextEpoch,
            ModelCheckpointIO.DatasetPhase nextPhase,
            long recordsProcessed
    ) {
    }

    /**
     * チェックポイント対応の事前学習・会話学習。
     *
     * requestTrainingStop() が呼ばれた場合、
     * 現在のレコードの処理が完了した境界で保存して終了する。
     */
    public TrainingResult trainDatasetsResumable(
            NewLanguageModelConfig config,
            Path tokenizerPath,
            Path checkpointPath
    ) throws IOException {

        Objects.requireNonNull(config);
        Objects.requireNonNull(tokenizerPath);
        Objects.requireNonNull(checkpointPath);

        int targetEpochs = config.trainingConfig().targetEpochs();
        if (Double.isNaN(currentLearningRate)) {
            currentLearningRate = config.trainingConfig().learningRate();
        }

        double maxGradientNorm = config.trainingConfig().maxGradientNorm();

        int completedEpochs = 0;

        while (trainingProgress.epoch() < targetEpochs) {

            int epoch = trainingProgress.epoch();

            // 完了後に目標Epoch数が増えた場合、次のEpochを開始する
            if (trainingProgress.phase() == ModelCheckpointIO.DatasetPhase.COMPLETE) {
                trainingProgress = new TrainingProgress(
                        epoch,
                        ModelCheckpointIO.DatasetPhase.PRETRAINING,
                        0
                );
            }

            DatasetTrainingStats pretrainingStats =
                    new DatasetTrainingStats(0.0, 0);

            DatasetTrainingStats conversationStats =
                    new DatasetTrainingStats(0.0, 0);

            // ==============================
            // Pretraining
            // ==============================

            if (trainingProgress.phase() == ModelCheckpointIO.DatasetPhase.PRETRAINING) {

                PhaseTrainingResult result = trainDatasetPhaseResumable(
                        config,
                        tokenizerPath,
                        checkpointPath,
                        config.pretrainingDataPattern(),
                        TrainingDataset.Type.PRETRAINING,
                        epoch,
                        ModelCheckpointIO.DatasetPhase.PRETRAINING,
                        maxGradientNorm,
                        config.trainingConfig().trainingWorkerCount(),
                        config.trainingConfig().batchSize()
                );

                pretrainingStats = result.stats();

                if (result.stopped()) {
                    return currentTrainingResult(false, completedEpochs);
                }

                // 事前学習完了。次は会話学習。
                trainingProgress = new TrainingProgress(
                        epoch,
                        ModelCheckpointIO.DatasetPhase.CONVERSATION,
                        0
                );

                saveTrainingCheckpoint(
                        config,
                        tokenizerPath,
                        checkpointPath
                );
            }

            // ==============================
            // Conversation
            // ==============================

            if (trainingProgress.phase() == ModelCheckpointIO.DatasetPhase.CONVERSATION) {

                PhaseTrainingResult result = trainDatasetPhaseResumable(
                        config,
                        tokenizerPath,
                        checkpointPath,
                        config.pretrainingDataPattern(),
                        TrainingDataset.Type.PRETRAINING,
                        epoch,
                        ModelCheckpointIO.DatasetPhase.PRETRAINING,
                        maxGradientNorm,
                        config.trainingConfig().trainingWorkerCount(),
                        config.trainingConfig().batchSize()
                );

                conversationStats = result.stats();

                if (result.stopped()) {
                    return currentTrainingResult(false, completedEpochs);
                }
            }

            // ==============================
            // Epoch completed
            // ==============================

            long trainingTargets = Math.addExact(
                    pretrainingStats.targetCount(),
                    conversationStats.targetCount()
            );

            double trainingLoss = trainingTargets == 0
                    ? Double.NaN
                    : (
                    pretrainingStats.weightedLoss()
                            + conversationStats.weightedLoss()
            ) / trainingTargets;

            int nextEpoch = epoch + 1;

            if (nextEpoch >= targetEpochs) {
                trainingProgress = new TrainingProgress(
                        targetEpochs,
                        ModelCheckpointIO.DatasetPhase.COMPLETE,
                        0
                );
            } else {
                trainingProgress = new TrainingProgress(
                        nextEpoch,
                        ModelCheckpointIO.DatasetPhase.PRETRAINING,
                        0
                );
            }

            // Epoch境界でも保存
            saveTrainingCheckpoint(
                    config,
                    tokenizerPath,
                    checkpointPath
            );

            // ==============================
            // Evaluation
            // ==============================

            DatasetTrainingStats pretrainingEval =
                    evaluateDatasetEpoch(
                            config.pretrainingDataPattern(),
                            TrainingDataset.Type.PRETRAINING
                    );

            DatasetTrainingStats conversationEval =
                    evaluateDatasetEpoch(
                            config.conversationDataPattern(),
                            TrainingDataset.Type.CONVERSATION
                    );

            long evaluationTargets = Math.addExact(
                    pretrainingEval.targetCount(),
                    conversationEval.targetCount()
            );

            if (evaluationTargets == 0) {
                throw new IllegalStateException(
                        "評価対象トークンがありません"
                );
            }

            double evaluationLoss = (
                    pretrainingEval.weightedLoss()
                            + conversationEval.weightedLoss()
            ) / evaluationTargets;

            System.out.printf(
                    "%n========== Epoch %d / %d ==========%n",
                    epoch + 1,
                    targetEpochs
            );

            System.out.printf(
                    "Training Loss (this run) : %.6f%n",
                    trainingLoss
            );

            System.out.printf(
                    "Post-Epoch Data Loss     : %.6f%n",
                    evaluationLoss
            );

            System.out.println("Checkpoint saved.");
            System.out.println("===================================");

            completedEpochs++;
        }

        return currentTrainingResult(true, completedEpochs);
    }

    public static ScalarBPELanguageModel loadTokenizer(
            Path tokenizerPath,
            ScalarBPEModelConfig config
    ) throws IOException {
        ByteLevelBPE tokenizer = ByteLevelBPEIO.load(tokenizerPath);

        return new ScalarBPELanguageModel(
                tokenizer,
                config,
                tokenizer.getMergeRules().size()
        );
    }

    public static ScalarBPELanguageModel loadTokenizer(
            Path tokenizerPath,
            NewLanguageModelConfig config
    ) throws IOException {

        ByteLevelBPE tokenizer = ByteLevelBPEIO.load(tokenizerPath);

        return new ScalarBPELanguageModel(
                tokenizer,
                config,
                tokenizer.getMergeRules().size()
        );
    }
    public static ScalarBPELanguageModel fromTokenizer(
            ByteLevelBPE tokenizer,
            NewLanguageModelConfig config
    ) {
        Objects.requireNonNull(tokenizer, "tokenizer");

        return new ScalarBPELanguageModel(
                tokenizer,
                config,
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

    public double trainSequence(
            EncodedSequence sequence,
            double learningRate,
            double maxGradientNorm
    ) {
        return model.train(
                sequence,
                learningRate,
                maxGradientNorm
        );
    }

    public EncodedSequence encodeTrainingData(TrainingData data) {
        return trainingDataEncoder.encode(data);
    }

    public double trainTrainingData(
            TrainingData data,
            double learningRate,
            double maxGradientNorm
    ) {
        EncodedSequence sequence = encodeTrainingData(data);

        return trainSequence(
                sequence,
                learningRate,
                maxGradientNorm
        );
    }

    public double evaluateLoss(TrainingData data) {
        return model.loss(encodeTrainingData(data));
    }

    public double evaluateLoss(EncodedSequence sequence) {
        return model.loss(sequence);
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

    public ConversationSession createConversationSession() {
        return createConversationSession(
                GenerationConfig.defaults()
        );
    }

    public ConversationSession createConversationSession(
            GenerationConfig config
    ) {
        return new ConversationSession(
                model,
                tokenizer,
                trainingDataEncoder,
                config
        );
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


        ScalarBPEModelConfig config = ScalarBPEModelConfig.defaults();

        ScalarBPELanguageModel languageModel = trainTokenizer(
                corpus,
                config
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
                config.epochs(),
                config.learningRate(),
                config.maxGradientNorm(),
                config.shuffleSeed()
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

    /**
     * TrainingDatasetを指定Epoch数だけ学習する。
     *
     * データセットはEpochごとに開き直すため、
     * 全データをメモリに保持する必要はない。
     *
     * @return 各Epochのトークン数で重み付けした平均Loss
     */
    public double[] trainDataset(
            Path directory,
            TrainingDataset.Type type,
            int epochs,
            double learningRate,
            double maxGradientNorm
    ) throws IOException {

        if (epochs <= 0) {
            throw new IllegalArgumentException(
                    "epochs must be positive"
            );
        }

        double[] epochLosses = new double[epochs];

        for (int epoch = 0; epoch < epochs; epoch++) {

            double totalLoss = 0.0;
            long totalTargets = 0;

            try (TrainingDataset dataset =
                         new TrainingDataset(directory, type)) {

                TrainingData data;

                while ((data = dataset.readNext()) != null) {

                    EncodedSequence sequence =
                            encodeTrainingData(data);

                    boolean[] lossMask = sequence.lossMask();

                    // 次トークン予測なので、位置0は対象外
                    int targetCount = 0;

                    for (int i = 1; i < lossMask.length; i++) {
                        if (lossMask[i]) {
                            targetCount++;
                        }
                    }

                    // 学習対象がないレコードはスキップ
                    if (targetCount == 0) {
                        continue;
                    }

                    double loss = model.train(
                            sequence,
                            learningRate,
                            maxGradientNorm
                    );

                    totalLoss += loss * targetCount;
                    totalTargets += targetCount;
                }
            }

            if (totalTargets == 0) {
                throw new IllegalStateException(
                        "学習対象トークンがありません。Epoch: "
                                + (epoch + 1)
                );
            }

            epochLosses[epoch] = totalLoss / totalTargets;
        }

        return epochLosses;
    }

    public static ScalarBPELanguageModel trainTokenizer(
            NewLanguageModelConfig config
    ) throws IOException {

        Objects.requireNonNull(config, "config");

        var tokenizerConfig = config.tokenizerConfig();

        if (!tokenizerConfig.createNew()) {
            throw new IllegalArgumentException(
                    "Tokenizer configuration is not set to create new"
            );
        }

        ByteLevelBPE initialTokenizer = new ByteLevelBPE();

        List<int[]> byteSequences = new ArrayList<>();

        // 事前学習データからテキストを収集
        collectDatasetSequences(
                initialTokenizer,
                config.pretrainingDataPattern(),
                TrainingDataset.Type.PRETRAINING,
                byteSequences
        );

        // 会話データからテキストを収集
        collectDatasetSequences(
                initialTokenizer,
                config.conversationDataPattern(),
                TrainingDataset.Type.CONVERSATION,
                byteSequences
        );

        if (byteSequences.isEmpty()) {
            throw new IOException(
                    "Tokenizer training data contains no text"
            );
        }

        boolean hasPair = byteSequences.stream()
                .anyMatch(sequence -> sequence.length >= 2);

        if (!hasPair) {
            throw new IOException(
                    "At least one training text must contain two or more bytes"
            );
        }

        BPETrainingConfig bpeConfig = new BPETrainingConfig(
                tokenizerConfig.targetVocabularySize(),
                tokenizerConfig.minimumPairFrequency(),
                tokenizerConfig.workerCount()
        );

        BPETrainingResult result =
                new BPETrainer(bpeConfig).train(byteSequences);

        ByteLevelBPE trainedTokenizer = new ByteLevelBPE(
                result.vocabulary().getMergeRules()
        );

        return new ScalarBPELanguageModel(
                trainedTokenizer,
                config,
                result.completedMergeCount()
        );
    }

    private static void collectDatasetSequences(
            ByteLevelBPE tokenizer,
            String pattern,
            TrainingDataset.Type type,
            List<int[]> sequences
    ) throws IOException {

        try (TrainingDataset dataset =
                     new TrainingDataset(pattern, type)) {

            TrainingData data;

            while ((data = dataset.readNext()) != null) {
                collectTrainingData(
                        tokenizer,
                        data,
                        sequences
                );
            }
        }
    }

    private static void collectTrainingData(
            ByteLevelBPE tokenizer,
            TrainingData data,
            List<int[]> sequences
    ) {

        if (data instanceof TrainingData.Document document) {

            collectContents(
                    tokenizer,
                    document.content(),
                    sequences
            );

        } else if (data instanceof TrainingData.Conversation conversation) {

            for (TrainingData.Turn turn : conversation.turns()) {
                for (TrainingData.Event event : turn.events()) {

                    collectContents(
                            tokenizer,
                            event.content(),
                            sequences
                    );
                }
            }

        } else {
            throw new IllegalArgumentException(
                    "Unsupported TrainingData type: "
                            + data.getClass().getName()
            );
        }
    }

    private static void collectContents(
            ByteLevelBPE tokenizer,
            List<TrainingData.Content> contents,
            List<int[]> sequences
    ) {

        for (TrainingData.Content content : contents) {

            if (content.type().equals("text")) {

                int[] encoded = tokenizer.encodeText(
                        content.value()
                );

                if (encoded.length > 0) {
                    sequences.add(encoded);
                }
            }

            // draftなどのネストされたContentも収集
            if (!content.content().isEmpty()) {
                collectContents(
                        tokenizer,
                        content.content(),
                        sequences
                );
            }
        }
    }

    public double[] trainDatasets(
            String pretrainingPattern,
            String conversationPattern,
            int epochs,
            double learningRate,
            double maxGradientNorm
    ) throws IOException {

        Objects.requireNonNull(pretrainingPattern, "pretrainingPattern");
        Objects.requireNonNull(conversationPattern, "conversationPattern");

        if (epochs <= 0) {
            throw new IllegalArgumentException("epochs must be positive");
        }

        double[] epochLosses = new double[epochs];

        for (int epoch = 0; epoch < epochs; epoch++) {

            // Training
            DatasetTrainingStats pretraining = trainDatasetEpoch(
                    pretrainingPattern,
                    TrainingDataset.Type.PRETRAINING,
                    learningRate,
                    maxGradientNorm
            );

            DatasetTrainingStats conversation = trainDatasetEpoch(
                    conversationPattern,
                    TrainingDataset.Type.CONVERSATION,
                    learningRate,
                    maxGradientNorm
            );

            long totalTargets = Math.addExact(
                    pretraining.targetCount(),
                    conversation.targetCount()
            );

            if (totalTargets == 0) {
                throw new IllegalStateException(
                        "学習対象トークンがありません"
                );
            }

            double trainingLoss = (
                    pretraining.weightedLoss()
                            + conversation.weightedLoss()
            ) / totalTargets;

            // Evaluate after the epoch
            DatasetTrainingStats pretrainingEval = evaluateDatasetEpoch(
                    pretrainingPattern,
                    TrainingDataset.Type.PRETRAINING
            );

            DatasetTrainingStats conversationEval = evaluateDatasetEpoch(
                    conversationPattern,
                    TrainingDataset.Type.CONVERSATION
            );

            long evaluationTargets = Math.addExact(
                    pretrainingEval.targetCount(),
                    conversationEval.targetCount()
            );

            if (evaluationTargets == 0) {
                throw new IllegalStateException(
                        "評価対象トークンがありません"
                );
            }

            double evaluationLoss = (
                    pretrainingEval.weightedLoss()
                            + conversationEval.weightedLoss()
            ) / evaluationTargets;

            epochLosses[epoch] = trainingLoss;

            // Display
            System.out.printf(
                    "%n========== Epoch %d / %d ==========%n",
                    epoch + 1,
                    epochs
            );

            System.out.printf(
                    "Training Loss        : %.6f%n",
                    trainingLoss
            );

            System.out.printf(
                    "Post-Epoch Data Loss : %.6f%n",
                    evaluationLoss
            );

            System.out.println("===================================");
        }

        return epochLosses;
    }

    private DatasetTrainingStats trainDatasetEpoch(
            String pattern,
            TrainingDataset.Type type,
            double learningRate,
            double maxGradientNorm
    ) throws IOException {

        double weightedLoss = 0.0;
        long targetCount = 0;

        try (TrainingDataset dataset = new TrainingDataset(pattern, type)) {

            TrainingData data;

            while ((data = dataset.readNext()) != null) {

                EncodedSequence sequence = encodeTrainingData(data);
                boolean[] mask = sequence.lossMask();

                int count = 0;

                // 次トークン予測なので位置0は対象外
                for (int i = 1; i < mask.length; i++) {
                    if (mask[i]) {
                        count++;
                    }
                }

                if (count == 0) {
                    continue;
                }

                double loss = model.train(
                        sequence,
                        learningRate,
                        maxGradientNorm
                );

                weightedLoss += loss * count;
                targetCount += count;
            }
        }

        return new DatasetTrainingStats(
                weightedLoss,
                targetCount
        );
    }

    private record DatasetTrainingStats(
            double weightedLoss,
            long targetCount
    ) {
    }

    private DatasetTrainingStats evaluateDatasetEpoch(
            String pattern,
            TrainingDataset.Type type
    ) throws IOException {

        double weightedLoss = 0.0;
        long targetCount = 0;

        try (TrainingDataset dataset =
                     new TrainingDataset(pattern, type)) {

            TrainingData data;

            while ((data = dataset.readNext()) != null) {

                EncodedSequence sequence = encodeTrainingData(data);
                boolean[] mask = sequence.lossMask();

                int count = 0;

                for (int i = 1; i < mask.length; i++) {
                    if (mask[i]) {
                        count++;
                    }
                }

                if (count == 0) {
                    continue;
                }

                double loss = model.loss(sequence);

                weightedLoss += loss * count;
                targetCount += count;
            }
        }

        return new DatasetTrainingStats(
                weightedLoss,
                targetCount
        );
    }

    public void setLearningRate(double learningRate) {
        if (!(learningRate > 0.0) || !Double.isFinite(learningRate)) {
            throw new IllegalArgumentException("Invalid learning rate");
        }

        currentLearningRate = learningRate;
    }

    public double getLearningRate() {
        if (!Double.isFinite(currentLearningRate)) {
            throw new IllegalStateException(
                    "Learning rate has not been initialized"
            );
        }

        return currentLearningRate;
    }

}
