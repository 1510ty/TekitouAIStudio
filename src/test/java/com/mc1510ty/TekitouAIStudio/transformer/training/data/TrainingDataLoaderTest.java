
package com.mc1510ty.TekitouAIStudio.transformer.training.data;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class TrainingDataLoaderTest {

    @TempDir
    Path tempDir;

    /**
     * テスト用JSONLファイルを作成する。
     */
    private Path createJsonl(String... lines)
            throws IOException {

        Path path = tempDir.resolve("training.jsonl");

        List<String> normalized =
                java.util.Arrays.stream(lines)
                        .map(String::strip)
                        .toList();

        Files.write(
                path,
                normalized,
                StandardCharsets.UTF_8
        );

        return path;
    }

    /**
     * 事前学習用Documentの読み込みテスト。
     */
    @Test
    void testReadDocument() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"document","loss":true,"content":[{"type":"text","value":"Transformerはニューラルネットワークの構造である。"}]}
                """
        );

        try (TrainingDataLoader loader =
                     new TrainingDataLoader(path)) {

            TrainingData data = loader.readNext();

            assertNotNull(data);
            assertInstanceOf(TrainingData.Document.class, data);

            TrainingData.Document document =
                    (TrainingData.Document) data;

            assertTrue(document.loss());
            assertEquals(1, document.content().size());

            TrainingData.Content content =
                    document.content().getFirst();

            assertEquals("text", content.type());
            assertEquals(
                    "Transformerはニューラルネットワークの構造である。",
                    content.value()
            );

            assertNull(content.loss());
            assertNull(loader.readNext());
        }
    }

    /**
     * 対話学習用Conversationの読み込みテスト。
     */
    @Test
    void testReadConversation() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"conversation","turns":[{"role":"user","loss":false,"events":[{"type":"message","content":[{"type":"text","value":"こんにちは"}]}]},{"role":"assistant","loss":true,"events":[{"type":"message","content":[{"type":"text","value":"こんにちは！"},{"type":"line_break"},{"type":"text","value":"今日はどうしたの？"}]}]}]}
                """
        );

        try (TrainingDataLoader loader =
                     new TrainingDataLoader(path)) {

            TrainingData data = loader.readNext();

            assertNotNull(data);
            assertInstanceOf(
                    TrainingData.Conversation.class,
                    data
            );

            TrainingData.Conversation conversation =
                    (TrainingData.Conversation) data;

            assertEquals(2, conversation.turns().size());

            // User Turn
            TrainingData.Turn user =
                    conversation.turns().get(0);

            assertEquals("user", user.role());
            assertFalse(user.loss());

            // Assistant Turn
            TrainingData.Turn assistant =
                    conversation.turns().get(1);

            assertEquals("assistant", assistant.role());
            assertTrue(assistant.loss());

            TrainingData.Event event =
                    assistant.events().getFirst();

            assertEquals("message", event.type());

            assertEquals(3, event.content().size());

            assertEquals(
                    "こんにちは！",
                    event.content().get(0).value()
            );

            assertEquals(
                    "line_break",
                    event.content().get(1).type()
            );

            assertNull(event.content().get(1).value());

            assertEquals(
                    "今日はどうしたの？",
                    event.content().get(2).value()
            );
        }
    }

    /**
     * Lossの継承情報が保持されるか確認する。
     */
    @Test
    void testLossInheritanceData() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"conversation","turns":[{"role":"assistant","loss":true,"events":[{"type":"message","content":[{"type":"text","value":"対象"},{"type":"text","value":"除外","loss":false}]}]}]}
                """
        );

        try (TrainingDataLoader loader =
                     new TrainingDataLoader(path)) {

            TrainingData.Conversation conversation =
                    (TrainingData.Conversation) loader.readNext();

            TrainingData.Turn turn =
                    conversation.turns().getFirst();

            TrainingData.Event event =
                    turn.events().getFirst();

            assertTrue(turn.loss());

            assertNull(event.loss());

            assertNull(event.content().get(0).loss());

            assertFalse(event.content().get(1).loss());
        }
    }

    /**
     * 複数レコードの逐次読み込みテスト。
     */
    @Test
    void testReadMultipleRecords() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"document","loss":true,"content":[{"type":"text","value":"文章A"}]}
                """,
                "",
                """
                {"record_type":"document","loss":false,"content":[{"type":"text","value":"文章B"}]}
                """
        );

        try (TrainingDataLoader loader =
                     new TrainingDataLoader(path)) {

            TrainingData first = loader.readNext();
            TrainingData second = loader.readNext();
            TrainingData third = loader.readNext();

            assertNotNull(first);
            assertNotNull(second);
            assertNull(third);

            assertTrue(
                    ((TrainingData.Document) first).loss()
            );

            assertFalse(
                    ((TrainingData.Document) second).loss()
            );

            assertEquals(3, loader.getLineNumber());
        }
    }

    /**
     * 未対応のrecord_typeを検出するテスト。
     */
    @Test
    void testUnknownRecordType() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"unknown"}
                """
        );

        try (TrainingDataLoader loader =
                     new TrainingDataLoader(path)) {

            IOException exception = assertThrows(
                    IOException.class,
                    loader::readNext
            );

            assertTrue(
                    exception.getMessage().contains(
                            "未対応のrecord_type"
                    )
            );

            assertTrue(
                    exception.getMessage().contains("1行目")
            );
        }
    }

    /**
     * JSONとして不正なデータを検出するテスト。
     */
    @Test
    void testInvalidJson() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"document","loss":true,"content":[
                """
        );

        try (TrainingDataLoader loader =
                     new TrainingDataLoader(path)) {

            assertThrows(
                    IOException.class,
                    loader::readNext
            );
        }
    }

    /**
     * 1行に複数のJSONが存在する場合のテスト。
     */
    @Test
    void testMultipleJsonValues() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"document","loss":true,"content":[]} {"record_type":"document","loss":true,"content":[]}
                """
        );

        try (TrainingDataLoader loader =
                     new TrainingDataLoader(path)) {

            IOException exception = assertThrows(
                    IOException.class,
                    loader::readNext
            );

            assertTrue(
                    exception.getMessage().contains(
                            "複数のJSON値"
                    )
            );
        }
    }

    @Test
    void testDocumentDefaultLoss() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"document","content":[{"type":"text","value":"文章"}]}
                """
        );

        try (TrainingDataLoader loader = new TrainingDataLoader(path)) {

            TrainingData.Document document =
                    (TrainingData.Document) loader.readNext();

            assertNull(document.loss());
            assertTrue(document.effectiveLoss());
        }
    }

    @Test
    void testTurnDefaultLoss() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"conversation","turns":[{"role":"user","events":[]},{"role":"assistant","events":[]}]}
                """
        );

        try (TrainingDataLoader loader = new TrainingDataLoader(path)) {

            TrainingData.Conversation conversation =
                    (TrainingData.Conversation) loader.readNext();

            assertFalse(
                    conversation.turns().get(0).effectiveLoss()
            );

            assertTrue(
                    conversation.turns().get(1).effectiveLoss()
            );
        }
    }

    @Test
    void testSearchAndConsoleResultDefaultLoss() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"conversation","turns":[{"role":"assistant","events":[{"type":"search","content":[{"type":"text","value":"検索語"}]},{"type":"search_result","content":[{"type":"text","value":"検索結果"}]},{"type":"console","content":[{"type":"text","value":"getNowTime"}]},{"type":"console_result","content":[{"type":"text","value":"15:37:55"}]}]}]}
                """
        );

        try (TrainingDataLoader loader = new TrainingDataLoader(path)) {

            TrainingData.Turn turn =
                    ((TrainingData.Conversation) loader.readNext())
                            .turns().getFirst();

            assertTrue(turn.events().get(0).effectiveLoss(
                    turn.effectiveLoss()
            ));

            assertFalse(turn.events().get(1).effectiveLoss(
                    turn.effectiveLoss()
            ));

            assertTrue(turn.events().get(2).effectiveLoss(
                    turn.effectiveLoss()
            ));

            assertFalse(turn.events().get(3).effectiveLoss(
                    turn.effectiveLoss()
            ));
        }
    }

    @Test
    void testNestedDraft() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"conversation","turns":[{"role":"assistant","events":[{"type":"message","content":[{"type":"draft","content":[{"type":"text","value":"最初の下書き"},{"type":"line_break"},{"type":"text","value":"2行目"}]},{"type":"text","value":"修正しよう。"},{"type":"draft","content":[{"type":"text","value":"修正後の下書き"}]},{"type":"draft_push"}]}]}]}
                """
        );

        try (TrainingDataLoader loader = new TrainingDataLoader(path)) {

            TrainingData.Turn turn =
                    ((TrainingData.Conversation) loader.readNext())
                            .turns().getFirst();

            List<TrainingData.Content> content =
                    turn.events().getFirst().content();

            assertEquals(4, content.size());

            TrainingData.Content firstDraft = content.get(0);

            assertEquals("draft", firstDraft.type());
            assertEquals(3, firstDraft.content().size());

            assertEquals(
                    "最初の下書き",
                    firstDraft.content().get(0).value()
            );

            assertEquals(
                    "line_break",
                    firstDraft.content().get(1).type()
            );

            assertEquals(
                    "2行目",
                    firstDraft.content().get(2).value()
            );

            assertEquals(
                    "修正後の下書き",
                    content.get(2).content().getFirst().value()
            );

            assertEquals("draft_push", content.get(3).type());
        }
    }

    @Test
    void testDraftLossInheritance() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"conversation","turns":[{"role":"assistant","events":[{"type":"message","content":[{"type":"draft","content":[{"type":"text","value":"対象"},{"type":"text","value":"除外","loss":false}]}]}]}]}
                """
        );

        try (TrainingDataLoader loader = new TrainingDataLoader(path)) {

            TrainingData.Turn turn =
                    ((TrainingData.Conversation) loader.readNext())
                            .turns().getFirst();

            TrainingData.Event event =
                    turn.events().getFirst();

            TrainingData.Content draft =
                    event.content().getFirst();

            assertTrue(turn.effectiveLoss());
            assertTrue(event.effectiveLoss(turn.effectiveLoss()));

            assertTrue(
                    draft.effectiveLoss(event.effectiveLoss(
                            turn.effectiveLoss()
                    ))
            );

            assertTrue(
                    draft.content().get(0).effectiveLoss(true)
            );

            assertFalse(
                    draft.content().get(1).effectiveLoss(true)
            );
        }
    }

    @Test
    void testExplicitLossOverridesDefaults() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"conversation","turns":[{"role":"user","loss":true,"events":[{"type":"message","loss":true,"content":[{"type":"text","value":"学習対象にする"}]}]}]}
                """
        );

        try (TrainingDataLoader loader = new TrainingDataLoader(path)) {

            TrainingData.Turn turn =
                    ((TrainingData.Conversation) loader.readNext())
                            .turns().getFirst();

            assertTrue(turn.effectiveLoss());

            assertTrue(
                    turn.events().getFirst().effectiveLoss(true)
            );
        }
    }

    @Test
    void testDraftRequiresNestedContent() throws IOException {

        Path path = createJsonl(
                """
                {"record_type":"conversation","turns":[{"role":"assistant","events":[{"type":"message","content":[{"type":"draft"}]}]}]}
                """
        );

        try (TrainingDataLoader loader = new TrainingDataLoader(path)) {

            assertThrows(
                    IOException.class,
                    loader::readNext
            );
        }
    }
}
