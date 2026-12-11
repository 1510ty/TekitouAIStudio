package com.mc1510ty.TekitouAIStudio;

import com.mc1510ty.TekitouAIStudio.CustomScalarLSTM.ConversationSession;
import com.mc1510ty.TekitouAIStudio.CustomScalarLSTM.ScalarBPELanguageModel;
import com.mc1510ty.TekitouAIStudio.model.LayerType;
import com.mc1510ty.TekitouAIStudio.model.NewLanguageModelConfig;
import com.mc1510ty.TekitouAIStudio.model.TrainingConfig;
import com.mc1510ty.TekitouAIStudio.training.data.TrainingDataset;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.Scanner;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

public class Main {
    private Scanner scanner;
    private getValueSystemIn getvaluesystemin;
//    private Transformer transformer;
private final BlockingQueue<String> consoleInput =
        new LinkedBlockingQueue<>();

    private volatile boolean consoleInputStarted;

    public void start(String[] args) throws IOException {

        scanner = new Scanner(System.in, System.getProperty("stdin.encoding"));
        getvaluesystemin = new getValueSystemIn(scanner);
        printStartMessage();
        IO.println("モードを選択:");
        IO.println("1: 完成したモデルを読み込む");
        IO.println("2: チェックポイントを読み込む");
        IO.println("3: モデルを新規作成");
        long mode = getvaluesystemin.getLongRangeScanner("モード: ", 1, 3);
        if (mode == 1) {
            IO.println("まだ未対応()");
        } else if (mode == 2) {
            resumeFromCheckpoint();
        } else if (mode == 3) {
            newModel();
        }


    }

    private void printStartMessage() {
        IO.println("======================");
        IO.println(" TekitouAIStudio");
        IO.println(" (C) 2023-2026 1510ty");
        IO.println("======================");
        IO.println();
        IO.println();
        //テストコード挿入可能場所



    }



    private void newModel() throws IOException {
        IO.println();
        IO.println("モデル新規作成ウィザード");
        IO.println();
        IO.println("モデルタイプを選択");
        IO.println("1: 言語(会話)");
        IO.println("2: 画像");
        IO.println("3: 音声");
        IO.println("4: 動画");
        IO.println();
        long modelType = getvaluesystemin.getLongRangeScanner("モデルタイプ: ", 1, 4);
        if (modelType == 1) {
            NewLanguageModelConfig config;

            while (true) {
                config = newLanguageModel();

                printNewLanguageModelConfig(config);

                if (getvaluesystemin.getYesNo(
                        "この設定でおｋ？"
                )) {
                    break;
                }

                IO.println("ウィザードを最初からやり直します");
            }

            createAndTrainLanguageModel(config);
        } else {
            IO.println("まだ未対応()");
        }
    }


    private boolean askConsoleYesNo(String prompt) throws IOException {
        while (true) {
            String value = readConsoleLine(prompt).strip();

            if (value.equalsIgnoreCase("y")) {
                return true;
            }

            if (value.equalsIgnoreCase("n")) {
                return false;
            }

            IO.println("y または n でお願いします。");
        }
    }

    private int readAdditionalEpochs(int currentTarget)
            throws IOException {

        int maximum = Integer.MAX_VALUE - currentTarget;

        while (true) {
            String value = readConsoleLine(
                    "追加するEpoch数: "
            ).strip();

            try {
                int result = Integer.parseInt(value);

                if (result > 0 && result <= maximum) {
                    return result;
                }
            } catch (NumberFormatException ignored) {
            }

            IO.println("正の整数で入力してください。");
        }
    }

    private NewLanguageModelConfig withTargetEpochs(
            NewLanguageModelConfig config,
            int targetEpochs
    ) {

        TrainingConfig old = config.trainingConfig();


        TrainingConfig updated = new TrainingConfig(
                targetEpochs,
                old.learningRate(),
                old.maxGradientNorm(),
                old.adamWeightDecay(),
                old.adamBeta1(),
                old.adamBeta2(),
                old.adamEpsilon(),
                old.shuffleSeed(),
                old.trainingWorkerCount(),
                old.batchSize()
        );

        return new NewLanguageModelConfig(
                config.modelName(),
                config.modelSavePath(),
                config.hiddenSize(),
                config.embeddingSize(),
                config.layerTypes(),
                config.tokenizerConfig(),
                config.pretrainingDataPattern(),
                config.conversationDataPattern(),
                updated,
                config.modelSeed()
        );
    }

    private void runTrainingSession(
            ScalarBPELanguageModel languageModel,
            NewLanguageModelConfig config,
            Path tokenizerPath,
            Path checkpointPath
    ) throws IOException {

        runTrainingSession(
                languageModel,
                config,
                tokenizerPath,
                checkpointPath,
                true,
                false
        );
    }

    private void runTrainingSession(
            ScalarBPELanguageModel languageModel,
            NewLanguageModelConfig config,
            Path tokenizerPath,
            Path checkpointPath,
            boolean startImmediately,
            boolean resumeAvailable
    ) throws IOException {

        startConsoleInputPump();

        NewLanguageModelConfig activeConfig = config;

        boolean shouldTrain = startImmediately;
        boolean canResume = resumeAvailable;

        while (true) {

            // ==============================
            // Training
            // ==============================

            if (shouldTrain) {

                IO.println();
                IO.println("=== Training Started ===");

                ScalarBPELanguageModel.TrainingResult result =
                        runTrainingWorker(
                                languageModel,
                                activeConfig,
                                tokenizerPath,
                                checkpointPath
                        );

                IO.println();

                IO.println(result.completed()
                        ? "=== Training Target Reached ==="
                        : "=== Training Paused ===");

                IO.println("Completed Epochs This Run: "
                        + result.completedEpochsThisRun());

                IO.println("Next Epoch: "
                        + (result.nextEpoch() + 1));

                IO.println("Next Phase: " + result.nextPhase());
                IO.println("Checkpoint: " + checkpointPath);

                if (result.completed()) {

                    canResume = false;

                    // 目標到達後の追加学習確認
                    if (askConsoleYesNo(
                            "目標Epochに到達しました。追加学習しますか？ (y/n): "
                    )) {

                        int additionalEpochs = readAdditionalEpochs(
                                activeConfig.trainingConfig().targetEpochs()
                        );

                        int newTarget = Math.addExact(
                                activeConfig.trainingConfig().targetEpochs(),
                                additionalEpochs
                        );

                        activeConfig = withTargetEpochs(
                                activeConfig,
                                newTarget
                        );

                        IO.println("New Target: " + newTarget);

                        continue;
                    }

                } else {
                    canResume = true;
                }

                shouldTrain = false;
            }

            // ==============================
            // Chat
            // ==============================

            ChatAction action = chat(
                    languageModel,
                    canResume
            );

            switch (action) {

                case EXIT -> {
                    IO.println("Program terminated.");
                    return;
                }

                case RESUME -> {
                    shouldTrain = true;
                    canResume = false;
                }

                case TRAIN -> {

                    if (!canResume) {

                        int additionalEpochs = readAdditionalEpochs(
                                activeConfig.trainingConfig().targetEpochs()
                        );

                        int newTarget = Math.addExact(
                                activeConfig.trainingConfig().targetEpochs(),
                                additionalEpochs
                        );

                        activeConfig = withTargetEpochs(
                                activeConfig,
                                newTarget
                        );

                        IO.println("New Target: " + newTarget);
                    }

                    shouldTrain = true;
                    canResume = false;
                }
            }
        }
    }

    private ScalarBPELanguageModel.TrainingResult runTrainingWorker(
            ScalarBPELanguageModel languageModel,
            NewLanguageModelConfig config,
            Path tokenizerPath,
            Path checkpointPath
    ) throws IOException {

        AtomicReference<ScalarBPELanguageModel.TrainingResult> result =
                new AtomicReference<>();

        AtomicReference<Exception> failure = new AtomicReference<>();

        Thread trainer = new Thread(() -> {
            try {
                result.set(languageModel.trainDatasetsResumable(
                        config,
                        tokenizerPath,
                        checkpointPath
                ));
            } catch (Exception e) {
                failure.set(e);
            }
        }, "TekitouAI-Training");

        trainer.start();

        IO.println();
        IO.println("=== Training Commands ===");
        IO.println("/pause       : 学習を一時停止して保存");
        IO.println("/chat        : 学習を一時停止してチャット");
        IO.println("/lr <value>  : Learning Rateを変更");
        IO.println("/lr          : 現在のLearning Rateを表示");
        IO.println("/help        : コマンド一覧");

        while (trainer.isAlive()) {

            String command;

            try {
                command = consoleInput.poll(
                        200,
                        TimeUnit.MILLISECONDS
                );
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Training controller interrupted", e);
            }

            if (command == null) {
                continue;
            }

            String normalized = command.strip();

// Learning Rate変更
            if (normalized.length() >= 4
                    && normalized.substring(0, 4).equalsIgnoreCase("/lr ")) {

                String value = normalized.substring(4).strip();

                try {
                    double newLearningRate = Double.parseDouble(value);

                    languageModel.setLearningRate(newLearningRate);

                    IO.println(
                            "Learning Rate changed: "
                                    + languageModel.getLearningRate()
                    );

                } catch (IllegalArgumentException e) {
                    IO.println("Invalid Learning Rate.");
                }

                continue;
            }

            switch (command.strip().toLowerCase()) {
                case "/pause", "/chat" -> {
                    IO.println("学習の停止を要求しました...");
                    languageModel.requestTrainingStop();
                }

                case "/help" -> {
                    IO.println();
                    IO.println("=== Training Commands ===");
                    IO.println("/pause       : 学習を一時停止して保存");
                    IO.println("/chat        : 学習を一時停止してチャット");
                    IO.println("/lr <value>  : Learning Rateを変更");
                    IO.println("/lr          : 現在のLearning Rateを表示");
                    IO.println("/help        : コマンド一覧");
                    IO.println();
                }

                case "/lr" -> {
                    IO.println(
                            "Current Learning Rate: "
                                    + languageModel.getLearningRate()
                    );
                }

                default -> IO.println(
                        "学習中です。/pause で一時停止できます。"
                );
            }
        }

        try {
            trainer.join();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Training interrupted", e);
        }

        Exception error = failure.get();

        if (error != null) {
            if (error instanceof IOException ioException) {
                throw ioException;
            }
            throw new IOException("Training failed", error);
        }

        if (result.get() == null) {
            throw new IOException("Training ended without a result");
        }

        return result.get();
    }


    private void startConsoleInputPump() {
        if (consoleInputStarted) {
            return;
        }

        consoleInputStarted = true;

        Thread reader = new Thread(() -> {
            while (true) {
                try {
                    consoleInput.offer(scanner.nextLine());
                } catch (NoSuchElementException e) {
                    break;
                }
            }
        }, "TekitouAI-ConsoleInput");

        reader.setDaemon(true);
        reader.start();
    }

    private String readConsoleLine(String prompt) throws IOException {
        IO.print(prompt);

        try {
            return consoleInput.take();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Console input interrupted", e);
        }
    }

    private void createAndTrainLanguageModel(
            NewLanguageModelConfig config
    ) throws IOException {

        IO.println();
        IO.println("=== Language Model Creation ===");

        // 現在実装されているアーキテクチャを確認
        for (LayerType type : config.layerTypes()) {
            if (type != LayerType.SCALAR_LSTM) {
                throw new UnsupportedOperationException(
                        type.getDisplayName() + " はまだ実装されていません。"
                );
            }
        }

        // 保存ディレクトリを作成
        Path modelDirectory = config.modelSavePath();

        Files.createDirectories(modelDirectory);

        // Tokenizerの作成または読み込み
        ScalarBPELanguageModel languageModel;

        if (config.tokenizerConfig().createNew()) {

            IO.println("BPE Tokenizerを学習しています...");

            languageModel =
                    ScalarBPELanguageModel.trainTokenizer(config);

        } else {

            IO.println("既存Tokenizerを読み込んでいます...");

            languageModel =
                    ScalarBPELanguageModel.loadTokenizer(
                            config.tokenizerConfig().existingTokenizerPath(),
                            config
                    );
        }

        // Tokenizerを保存
        Path tokenizerPath = modelDirectory.resolve(
                config.modelName() + ".taistok"
        );

        languageModel.saveTokenizer(tokenizerPath);

        IO.println("Tokenizer保存完了: " + tokenizerPath);

        // 学習開始
        Path checkpointPath = modelDirectory.resolve(
                config.modelName() + ".taicp"
        );

        IO.println();
        IO.println("Checkpoint: " + checkpointPath);

        runTrainingSession(
                languageModel,
                config,
                tokenizerPath,
                checkpointPath
        );

    }

    private NewLanguageModelConfig newLanguageModel() {
        IO.println();
        IO.println("=== 新規言語モデルウィザード ===");

        String modelName = getvaluesystemin.taiwa("モデル名を入力してください: ");
        String modelSavePathStr = getvaluesystemin.taiwa("モデルの保存先を入力してください: ");

        long hiddenSize = getvaluesystemin.getLongScanner(
                "隠れ層の次元数を入力してください: "
        );

        long embeddingSize = getvaluesystemin.getLongScanner(
                "埋め込み層の次元数を入力してください: "
        );

        List<LayerType> layerTypes = new ArrayList<>();

        IO.println();
        IO.println("モデルアーキテクチャ入力");
        IO.println("1: Scalar LSTM");
        IO.println("2: Matrix LSTM");
        IO.println("3: Transformer");
        IO.println();
        IO.println("層構成を入力してください");
        IO.println("例: 1,2,3,1,2,3,1,2,3");
        IO.println("  0: 入力完了");
        IO.println(" -1: 全リセット");
        IO.println();

        while (true) {
            String input = getvaluesystemin.taiwa(
                    "Layer Configuration > "
            ).strip();

            // 全リセット
            if (input.equals("-1")) {
                layerTypes.clear();

                IO.println("層構成をリセットしました。");
                continue;
            }

            String[] values = input.split(",", -1);

            List<LayerType> additions = new ArrayList<>();
            boolean finish = false;
            boolean invalid = false;

            // 入力値を解析
            for (int i = 0; i < values.length; i++) {
                String value = values[i].strip();

                try {
                    int type = Integer.parseInt(value);

                    if (type == -1) {
                        invalid = true;
                        break;
                    }

                    if (type == 0) {
                        if (i != values.length - 1) {
                            invalid = true;
                            break;
                        }

                        finish = true;
                        break;
                    }

                    if (type < 1 || type > 3) {
                        invalid = true;
                        break;
                    }

                    additions.add(LayerType.fromId(type));

                } catch (NumberFormatException e) {
                    invalid = true;
                    break;
                }
            }

            if (invalid) {
                IO.println("1~3,0,-1のどれかでお願いします()");
                continue;
            }

            // 正常な入力だけ追加
            layerTypes.addAll(additions);

            if (finish) {
                if (layerTypes.isEmpty()) {
                    IO.println("0層だと何も起きないよ()");
                    continue;
                }

                break;
            }

            IO.println("現在の層数: " + layerTypes.size());
        }

        // 構成を表示
        IO.println();
        IO.println("プレビュー:");

        for (int i = 0; i < layerTypes.size(); i++) {
            IO.println(
                    "Layer " + (i + 1) + ": "
                            + layerTypes.get(i).getDisplayName()
            );
        }

        IO.println();


        long targetVocabularySize = 0;
        long minimumPairFrequency = 0;
        Path existingTokenizerPath = null;
        boolean isNewTokenizer = getvaluesystemin.getYesNo("トークナイザーを新規作成する場合はy、既存のものを使用する場合はnを入力してください: ");
        if (isNewTokenizer) {
            targetVocabularySize = getvaluesystemin.getLongScanner("目標語彙数を入力してください(推奨999999): ");
            minimumPairFrequency = getvaluesystemin.getLongScanner("最小ペア頻度を入力してください(推奨2): ");
        } else {
            while (true) {
                try {
                    Path candidate = Path.of(
                            getvaluesystemin.taiwa(
                                    "トークナイザーのパスを入力してください: "
                            )
                    );

                    if (Files.isRegularFile(candidate)) {
                        existingTokenizerPath = candidate;
                        break;
                    }

                    IO.println(
                            "Tokenizerファイルが見つかりません: " + candidate
                    );

                } catch (IllegalArgumentException e) {
                    IO.println("パスの形式が正しくないです");
                }
            }
        }
        String pretrainingDataPath = readValidatedDatasetPattern(
                "事前学習データのパスを入力してください: ",
                TrainingDataset.Type.PRETRAINING
        );

        String conversationDataPath = readValidatedDatasetPattern(
                "対話学習データのパスを入力してください: ",
                TrainingDataset.Type.CONVERSATION
        );

        long seed = getvaluesystemin.getLongScanner("モデルのシード値を入力してください: ");


        int availableProcessors = Math.max(
                1,
                Runtime.getRuntime().availableProcessors()
        );

        int tokenizerWorkerCount = Math.clamp(
                availableProcessors,
                1,
                4
        );


        IO.println();
        IO.println("=== Training Configuration ===");

        int trainingWorkerCount = Math.toIntExact(
                getvaluesystemin.getLongRangeScanner(
                        "Training Worker Count (推奨4): ",
                        1,
                        availableProcessors
                )
        );

        int batchSize = Math.toIntExact(
                getvaluesystemin.getLongRangeScanner(
                        "Batch Size (推奨16): ",
                        1,
                        1_000_000
                )
        );

        int targetEpochs = Math.toIntExact(
                getvaluesystemin.getLongScanner(
                        "目標Epoch数を入力してください (推奨30): "
                )
        );

        double learningRate = Double.parseDouble(
                getvaluesystemin.taiwa(
                        "Learning Rateを入力してください (推奨0.01): "
                ).strip()
        );

        double maxGradientNorm = Double.parseDouble(
                getvaluesystemin.taiwa(
                        "Maximum Gradient Normを入力してください (推奨1.0): "
                ).strip()
        );

        IO.println();
        IO.println("=== AdamW Configuration ===");

        double adamWeightDecay = Double.parseDouble(
                getvaluesystemin.taiwa(
                        "Weight Decayを入力してください (推奨0.01): "
                ).strip()
        );

        double adamBeta1 = Double.parseDouble(
                getvaluesystemin.taiwa(
                        "Beta 1を入力してください (推奨0.9): "
                ).strip()
        );

        double adamBeta2 = Double.parseDouble(
                getvaluesystemin.taiwa(
                        "Beta 2を入力してください (推奨0.999): "
                ).strip()
        );

        double adamEpsilon = Double.parseDouble(
                getvaluesystemin.taiwa(
                        "Epsilonを入力してください (推奨1e-8): "
                ).strip()
        );

        long shuffleSeed = getvaluesystemin.getLongScanner(
                "シャッフル用Seedを入力してください: "
        );
        return new NewLanguageModelConfig(
                modelName,
                Path.of(modelSavePathStr),

                Math.toIntExact(hiddenSize),
                Math.toIntExact(embeddingSize),

                layerTypes,

                new NewLanguageModelConfig.TokenizerConfig(
                        isNewTokenizer,
                        Math.toIntExact(targetVocabularySize),
                        Math.toIntExact(minimumPairFrequency),
                        tokenizerWorkerCount,
                        existingTokenizerPath
                ),

                pretrainingDataPath,
                conversationDataPath,


                new TrainingConfig(
                        targetEpochs,
                        learningRate,
                        maxGradientNorm,

                        adamWeightDecay,
                        adamBeta1,
                        adamBeta2,
                        adamEpsilon,

                        shuffleSeed,
                        trainingWorkerCount,
                        batchSize
                ),

                seed
        );
    }

    private void printNewLanguageModelConfig(
            NewLanguageModelConfig config
    ) {
        IO.println();
        IO.println("========== Model Configuration ==========");

        IO.println("Model Name: " + config.modelName());
        IO.println("Save Path: " + config.modelSavePath());

        IO.println();
        IO.println("=== Model Architecture ===");

        IO.println("Embedding Size: " + config.embeddingSize());
        IO.println("Hidden Size: " + config.hiddenSize());

        for (int i = 0; i < config.layerTypes().size(); i++) {
            IO.println(
                    "Layer " + (i + 1) + ": "
                            + config.layerTypes().get(i).getDisplayName()
            );
        }

        IO.println("Total Layers: " + config.layerTypes().size());

        IO.println();
        IO.println("=== Tokenizer ===");

        var tokenizer = config.tokenizerConfig();

        if (tokenizer.createNew()) {
            IO.println("Type: New BPE");
            IO.println("Target Vocabulary Size: "
                    + tokenizer.targetVocabularySize());
            IO.println("Minimum Pair Frequency: "
                    + tokenizer.minimumPairFrequency());
            IO.println("Worker Count: " + tokenizer.workerCount());
        } else {
            IO.println("Type: Existing Tokenizer");
            IO.println("Path: " + tokenizer.existingTokenizerPath());
        }

        IO.println();
        IO.println("=== Training Data ===");

        IO.println("Pretraining: " + config.pretrainingDataPattern());
        IO.println("Conversation: " + config.conversationDataPattern());

        IO.println();
        IO.println("=== Training Configuration ===");

        var training = config.trainingConfig();

        IO.println("Training Workers: " + training.trainingWorkerCount());
        IO.println("Batch Size: " + training.batchSize());

        IO.println("Target Epochs: " + training.targetEpochs());
        IO.println("Learning Rate: " + training.learningRate());
        IO.println("Maximum Gradient Norm: "
                + training.maxGradientNorm());

        IO.println();
        IO.println("=== AdamW ===");

        IO.println("Weight Decay: " + training.adamWeightDecay());
        IO.println("Beta 1: " + training.adamBeta1());
        IO.println("Beta 2: " + training.adamBeta2());
        IO.println("Epsilon: " + training.adamEpsilon());

        IO.println();
        IO.println("=== Initialization ===");

        IO.println("Model Seed: " + config.modelSeed());
        IO.println("Shuffle Seed: " + training.shuffleSeed());

        IO.println("==========================================");
    }

    private void resumeFromCheckpoint() throws IOException {

        IO.println();
        IO.println("=== Load Training Checkpoint ===");

        Path checkpointPath = Path.of(
                getvaluesystemin.taiwa("Checkpoint path (.taicp): ")
        );

        // チェックポイントを読み込んで設定を確認
        ModelCheckpointIO.Checkpoint checkpoint =
                ModelCheckpointIO.load(checkpointPath);

        ModelCheckpointIO.Metadata metadata = checkpoint.metadata();
        var optimizer = checkpoint.optimizerSnapshot();

        IO.println();
        IO.println("=== Checkpoint Information ===");

        IO.println("Model Name       : " + metadata.modelName());
        IO.println("Vocabulary Size  : " + metadata.vocabularySize());

        IO.println("Embedding Size   : " + metadata.embeddingSize());
        IO.println("Hidden Size      : " + metadata.hiddenSize());

        IO.println("Layers           : "
                + String.join(
                " -> ",
                metadata.layerTypes().stream()
                        .map(LayerType::getDisplayName)
                        .toList()
        ));

        IO.println();

        IO.println("Epoch Progress   : "
                + metadata.epoch() + " / " + metadata.targetEpochs());

        IO.println("Phase            : " + metadata.phase());
        IO.println("Processed Records: " + metadata.recordsProcessed());
        IO.println("Optimizer Step   : " + optimizer.step());

        IO.println();

        IO.println("Learning Rate    : " + metadata.learningRate());
        IO.println("Max Gradient Norm: " + metadata.maxGradientNorm());

        IO.println("Weight Decay     : " + optimizer.weightDecay());
        IO.println("Adam Beta1       : " + optimizer.beta1());
        IO.println("Adam Beta2       : " + optimizer.beta2());
        IO.println("Adam Epsilon     : " + optimizer.epsilon());

        IO.println("Shuffle Seed     : " + metadata.shuffleSeed());
        IO.println("Model Seed       : " + metadata.modelSeed());

        IO.println();
        IO.println("Tokenizer        : " + metadata.tokenizerPath());
        IO.println("Pretraining Data : " + metadata.pretrainingDataPattern());
        IO.println("Conversation Data: " + metadata.conversationDataPattern());

        IO.println("Training Workers : " + metadata.trainingWorkerCount());
        IO.println("Batch Size       : " + metadata.batchSize());

        // まず学習するか確認
        IO.println();

        boolean resumeTraining =
                getvaluesystemin.getYesNo(
                        "学習を再開しますか？ (y/n): "
                );

        int newTargetEpochs = metadata.targetEpochs();

        if (resumeTraining) {

            int minimumAdditionalEpochs =
                    metadata.phase() == ModelCheckpointIO.DatasetPhase.COMPLETE
                            ? 1
                            : 0;

            int maxAdditionalEpochs =
                    Integer.MAX_VALUE - metadata.targetEpochs();

            long additionalEpochs =
                    getvaluesystemin.getLongRangeScanner(
                            "追加するEpoch数: ",
                            minimumAdditionalEpochs,
                            maxAdditionalEpochs
                    );

            newTargetEpochs = Math.addExact(
                    metadata.targetEpochs(),
                    Math.toIntExact(additionalEpochs)
            );
        }

        IO.println();
        IO.println("Original Target: " + metadata.targetEpochs());
        IO.println("New Target     : " + newTargetEpochs);

        // 保存されていた設定からConfigを復元
        Path tokenizerPath = Path.of(metadata.tokenizerPath());

        var tokenizerConfig =
                new NewLanguageModelConfig.TokenizerConfig(
                        false,
                        0,
                        0,
                        0,
                        tokenizerPath
                );

        int trainingWorkerCount = metadata.trainingWorkerCount();

        if (resumeTraining) {

            int availableProcessors = Math.max(
                    1,
                    Runtime.getRuntime().availableProcessors()
            );

            trainingWorkerCount = Math.toIntExact(
                    getvaluesystemin.getLongRangeScanner(
                            "Training Worker Count: ",
                            1,
                            availableProcessors
                    )
            );
        }

        TrainingConfig trainingConfig = new TrainingConfig(
                newTargetEpochs,
                metadata.learningRate(),
                metadata.maxGradientNorm(),
                optimizer.weightDecay(),
                optimizer.beta1(),
                optimizer.beta2(),
                optimizer.epsilon(),
                metadata.shuffleSeed(),
                trainingWorkerCount,
                metadata.batchSize()
        );

        NewLanguageModelConfig config = new NewLanguageModelConfig(
                metadata.modelName(),
                checkpointPath.toAbsolutePath().getParent(),
                metadata.hiddenSize(),
                metadata.embeddingSize(),
                metadata.layerTypes(),
                tokenizerConfig,
                metadata.pretrainingDataPattern(),
                metadata.conversationDataPattern(),
                trainingConfig,
                metadata.modelSeed()
        );

        // モデル・Tokenizer・Optimizer状態を復元
        IO.println();
        IO.println("Loading model and optimizer state...");

        ScalarBPELanguageModel languageModel =
                ScalarBPELanguageModel.loadCheckpoint(
                        checkpointPath,
                        config
                );

        IO.println("Checkpoint restored!");

        // 学習再開
        IO.println();
        IO.println("=== Training Resumed ===");

        runTrainingSession(
                languageModel,
                config,
                tokenizerPath,
                checkpointPath,
                resumeTraining,
                metadata.phase() != ModelCheckpointIO.DatasetPhase.COMPLETE
        );
    }



    private enum ChatAction {
        EXIT,
        RESUME,
        TRAIN
    }

    private ChatAction chat(
            ScalarBPELanguageModel languageModel,
            boolean allowResume
    ) throws IOException {

        ConversationSession session =
                languageModel.createConversationSession();

        IO.println();
        IO.println("================================");
        IO.println(" TekitouAIStudio Chat");
        IO.println(allowResume
                ? " Training Paused"
                : " Training Completed");
        IO.println("================================");

        IO.println("/clear  : 会話履歴をクリア");
        IO.println("/train  : 追加学習を開始");
        IO.println("/help   : コマンド一覧");
        IO.println("/exit   : 終了");

        if (allowResume) {
            IO.println("/resume : 学習を再開");
        }

        IO.println();

        while (true) {

            String input = readConsoleLine("You> ").strip();

            if (input.regionMatches(true, 0, "/lr ", 0, 4)) {
                try {
                    double value = Double.parseDouble(input.substring(4).strip());

                    languageModel.setLearningRate(value);

                    IO.println("Learning Rate changed: "
                            + languageModel.getLearningRate());

                } catch (IllegalArgumentException e) {
                    IO.println("Invalid Learning Rate.");
                }

                continue;
            }

            switch (input.toLowerCase()) {

                case "/resume" -> {
                    if (allowResume) {
                        return ChatAction.RESUME;
                    }

                    IO.println("再開可能な学習はありません。/train を使用してください。");
                    continue;
                }

                case "/train" -> {
                    return ChatAction.TRAIN;
                }

                case "/exit" -> {
                    IO.println("Chat session ended.");
                    return ChatAction.EXIT;
                }

                case "/clear" -> {
                    session.reset();
                    IO.println("会話履歴をクリアしました。");
                    continue;
                }

                case "/lr" -> {
                    IO.println("Current Learning Rate: "
                            + languageModel.getLearningRate());
                    continue;
                }

                case "/help" -> {
                    IO.println();
                    IO.println("=== Chat Commands ===");
                    IO.println("/clear  : 会話履歴をクリア");
                    IO.println("/train  : 追加学習を開始");
                    IO.println("/lr <value> : Learning Rate変更");
                    IO.println("/lr        : 現在のLearning Rate表示");
                    IO.println("/help   : コマンド一覧");
                    IO.println("/exit   : 終了");

                    if (allowResume) {
                        IO.println("/resume : 学習を再開");
                    }

                    IO.println();
                    continue;
                }
            }

            if (input.isEmpty()) {
                continue;
            }

            String response = session.generate(input);

            IO.println();
            IO.println("AI> " + response);
            IO.println();
        }
    }

    private String readValidatedDatasetPattern(
            String prompt,
            TrainingDataset.Type type
    ) {

        while (true) {

            String pattern = getvaluesystemin.taiwa(prompt).strip();

            try (TrainingDataset dataset =
                         new TrainingDataset(pattern, type)) {

                // 最初のレコードを実際に読み込み、record_typeも確認
                if (dataset.readNext() == null) {
                    throw new IOException(
                            "学習データが空です: " + pattern
                    );
                }

                return pattern;

            } catch (IOException | IllegalArgumentException e) {

                IO.println();
                IO.println("学習データの検証に失敗しました。");
                IO.println(e.getMessage());
                IO.println("このデータパスだけ再入力してください。");
                IO.println();
            }
        }
    }


}
