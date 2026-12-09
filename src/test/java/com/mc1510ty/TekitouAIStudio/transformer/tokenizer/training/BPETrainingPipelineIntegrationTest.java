
package com.mc1510ty.TekitouAIStudio.transformer.tokenizer.training;

import com.mc1510ty.TekitouAIStudio.transformer.tokenizer.BpeVocabulary;
import com.mc1510ty.TekitouAIStudio.transformer.tokenizer.ByteLevelBPE;
import com.mc1510ty.TekitouAIStudio.transformer.tokenizer.ByteLevelBPEIO;
import com.mc1510ty.TekitouAIStudio.transformer.tokenizer.Tokenizer;
import com.mc1510ty.TekitouAIStudio.transformer.training.data.TrainingDataset;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class BPETrainingPipelineIntegrationTest {

    @TempDir
    Path tempDir;

    @Test
    void trainsTokenizerFromJsonlDataset() throws IOException {

        // JSONLデータを作成
        Path path = tempDir.resolve("0.zizenn.jsonl");

        Files.writeString(
                path,
                """
                {"record_type":"document","content":[{"type":"text","value":"abababab"}]}
                {"record_type":"document","content":[{"type":"text","value":"abababab"}]}
                """,
                StandardCharsets.UTF_8
        );

        // 初期Tokenizer
        BpeVocabulary initialVocabulary =
                new BpeVocabulary(List.of());

        Tokenizer initialTokenizer =
                new ByteLevelBPE(
                        initialVocabulary.getMergeRules()
                );

        // BPE学習用Sequenceを構築
        BPETrainingDataBuilder builder =
                new BPETrainingDataBuilder(initialTokenizer);

        List<int[]> sequences;

        try (TrainingDataset dataset =
                     new TrainingDataset(
                             tempDir,
                             TrainingDataset.Type.PRETRAINING
                     )) {

            sequences = builder.build(dataset);
        }

        // Sequenceの内容を確認
        assertEquals(2, sequences.size());

        assertArrayEquals(
                new int[]{97, 98, 97, 98, 97, 98, 97, 98},
                sequences.get(0)
        );

        assertArrayEquals(
                new int[]{97, 98, 97, 98, 97, 98, 97, 98},
                sequences.get(1)
        );

        // BPE学習を実行
        BPETrainingConfig config =
                new BPETrainingConfig(
                        276,
                        2,
                        2
                );

        BPETrainer trainer =
                new BPETrainer(config);

        BPETrainingResult result =
                trainer.train(sequences);

        // 学習結果を検証
        assertEquals(274, result.initialVocabSize());
        assertEquals(276, result.targetVocabSize());
        assertEquals(276, result.finalVocabSize());

        assertEquals(16, result.initialTokenCount());
        assertEquals(4, result.finalTokenCount());

        assertEquals(2, result.completedMergeCount());
        assertEquals(0, result.remainingMergeCount());

        assertTrue(result.targetVocabSizeReached());

        assertEquals(
                BPETrainingResult.StopReason.TARGET_VOCAB_SIZE_REACHED,
                result.stopReason()
        );


// 学習済みTokenizerを構築
        ByteLevelBPE trainedTokenizer =
                new ByteLevelBPE(
                        result.vocabulary().getMergeRules()
                );

// 保存
        Path tokenizerPath = tempDir.resolve("tokenizer.bin");

        ByteLevelBPEIO.save(
                trainedTokenizer,
                tokenizerPath
        );

        assertTrue(Files.isRegularFile(tokenizerPath));

// 読み込み
        ByteLevelBPE loadedTokenizer =
                ByteLevelBPEIO.load(tokenizerPath);

// 語彙・Merge Ruleの一致
        assertEquals(
                trainedTokenizer.getMergeRules(),
                loadedTokenizer.getMergeRules()
        );

// エンコード結果の一致
        for (String text : List.of(
                "abababab",
                "Java Edition",
                "日本語"
        )) {
            int[] originalTokens =
                    trainedTokenizer.encodeText(text);

            int[] loadedTokens =
                    loadedTokenizer.encodeText(text);

            assertArrayEquals(
                    originalTokens,
                    loadedTokens
            );

            // デコード結果も確認
            assertEquals(
                    text,
                    loadedTokenizer.decodeText(loadedTokens)
            );
        }

// 学習したMerge Ruleが実際に使われることも確認
        assertArrayEquals(
                new int[]{275, 275},
                loadedTokenizer.encodeText("abababab")
        );

    }
}
