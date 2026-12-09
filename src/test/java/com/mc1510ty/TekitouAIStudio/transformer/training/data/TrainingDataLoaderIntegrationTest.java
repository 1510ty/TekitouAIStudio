
package com.mc1510ty.TekitouAIStudio.transformer.training.data;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class TrainingDataLoaderIntegrationTest {

    @TempDir
    Path tempDir;

    @Test
    void testReadCompleteConversationSample() throws IOException {

        String json = """
                {
                  "record_type": "conversation",
                  "turns": [
                    {
                      "role": "user",
                      "loss": false,
                      "events": [
                        {
                          "type": "message",
                          "content": [
                            {
                              "type": "text",
                              "value": "マイクラの最新バージョンを教えて"
                            }
                          ]
                        }
                      ]
                    },
                    {
                      "role": "assistant",
                      "loss": true,
                      "events": [
                        {
                          "type": "message",
                          "content": [
                            {
                              "type": "text",
                              "value": "MinecraftにはJava EditionとBedrock Editionの2つがある。それぞれを調べる。時間がかかりそうなので、先にユーザーに説明する。"
                            },
                            {
                              "type": "draft",
                              "content": [
                                {
                                  "type": "text",
                                  "value": "Minecraftの最新バージョンはエディションによって異なります。"
                                },
                                {
                                  "type": "line_break"
                                },
                                {
                                  "type": "text",
                                  "value": "最新の情報を調べますので少々お待ちください。"
                                }
                              ]
                            },
                            {
                              "type": "text",
                              "value": "問題なさそうだ。これを送る。"
                            },
                            {
                              "type": "draft_push"
                            }
                          ]
                        },
                        {
                          "type": "search",
                          "content": [
                            {
                              "type": "text",
                              "value": "Minecraft Java Edition 最新バージョン"
                            }
                          ]
                        },
                        {
                          "type": "search_result",
                          "loss": false,
                          "content": [
                            {
                              "type": "text",
                              "value": "Minecraft Java Editionの最新バージョンは26.3です。"
                            }
                          ]
                        },
                        {
                          "type": "message",
                          "content": [
                            {
                              "type": "text",
                              "value": "Java Editionの最新バージョンは26.3。Bedrock Editionも調べる。"
                            }
                          ]
                        },
                        {
                          "type": "search",
                          "content": [
                            {
                              "type": "text",
                              "value": "Minecraft Bedrock Edition 最新バージョン"
                            }
                          ]
                        },
                        {
                          "type": "search_result",
                          "loss": false,
                          "content": [
                            {
                              "type": "text",
                              "value": "Minecraft Bedrock Editionの最新バージョンは26.65です。"
                            }
                          ]
                        },
                        {
                          "type": "message",
                          "content": [
                            {
                              "type": "text",
                              "value": "Java Editionの最新バージョンは26.3、Bedrock Editionは26.65のようだ。下書きをする。"
                            },
                            {
                              "type": "draft",
                              "content": [
                                {
                                  "type": "text",
                                  "value": "Minecraftの最新バージョンはエディションによって異なります。"
                                },
                                {
                                  "type": "line_break"
                                },
                                {
                                  "type": "text",
                                  "value": "Java Edition(Java版)の最新バージョンは26.3、Bedrock Edition(統合版)の最新バージョンは26...65です。"
                                }
                              ]
                            },
                            {
                              "type": "text",
                              "value": "おや、.が多すぎる。修正しよう。"
                            },
                            {
                              "type": "draft",
                              "content": [
                                {
                                  "type": "text",
                                  "value": "Minecraftの最新バージョンはエディションによって異なります。"
                                },
                                {
                                  "type": "line_break"
                                },
                                {
                                  "type": "text",
                                  "value": "Java Edition(Java版)の最新バージョンは26.3、Bedrock Edition(統合版)の最新バージョンは26.65です。"
                                }
                              ]
                            },
                            {
                              "type": "text",
                              "value": "問題なさそうだ。これで決定とする。"
                            },
                            {
                              "type": "draft_push"
                            },
                            {
                              "type": "text",
                              "value": "完了。"
                            }
                          ]
                        }
                      ]
                    },
                    {
                      "role": "user",
                      "loss": false,
                      "events": [
                        {
                          "type": "message",
                          "content": [
                            {
                              "type": "text",
                              "value": "現在時刻は？"
                            }
                          ]
                        }
                      ]
                    },
                    {
                      "role": "assistant",
                      "loss": true,
                      "events": [
                        {
                          "type": "console",
                          "content": [
                            {
                              "type": "text",
                              "value": "getNowTime"
                            }
                          ]
                        },
                        {
                          "type": "console_result",
                          "loss": false,
                          "content": [
                            {
                              "type": "text",
                              "value": "15:37:55"
                            }
                          ]
                        },
                        {
                          "type": "message",
                          "content": [
                            {
                              "type": "draft",
                              "content": [
                                {
                                  "type": "text",
                                  "value": "現在時刻は 15時37分です。"
                                }
                              ]
                            },
                            {
                              "type": "draft_push"
                            }
                          ]
                        }
                      ]
                    }
                  ]
                }
                """;

        // JSONを1物理行に変換してJSONLとして保存
        String jsonLine = String.join(
                "",
                json.stripIndent()
                        .lines()
                        .map(String::strip)
                        .toList()
        );

        Path path = tempDir.resolve("conversation.taiwa.jsonl");

        Files.writeString(
                path,
                jsonLine + System.lineSeparator(),
                StandardCharsets.UTF_8
        );

        try (TrainingDataLoader loader = new TrainingDataLoader(path)) {

            TrainingData data = loader.readNext();

            assertNotNull(data);
            assertInstanceOf(TrainingData.Conversation.class, data);

            TrainingData.Conversation conversation =
                    (TrainingData.Conversation) data;

            // Turnの数と順序
            List<TrainingData.Turn> turns = conversation.turns();

            assertEquals(4, turns.size());

            assertEquals("user", turns.get(0).role());
            assertEquals("assistant", turns.get(1).role());
            assertEquals("user", turns.get(2).role());
            assertEquals("assistant", turns.get(3).role());

            // TurnのLoss
            assertFalse(turns.get(0).effectiveLoss());
            assertTrue(turns.get(1).effectiveLoss());
            assertFalse(turns.get(2).effectiveLoss());
            assertTrue(turns.get(3).effectiveLoss());

            // 最初のUser Message
            TrainingData.Event firstUserMessage =
                    assertEvent(turns.get(0), 0, "message", false);

            assertEquals(
                    "マイクラの最新バージョンを教えて",
                    text(firstUserMessage.content().getFirst())
            );

            // 最初のAssistant Turn
            TrainingData.Turn firstAssistant = turns.get(1);

            assertEquals(7, firstAssistant.events().size());

            // 最初のMessage
            TrainingData.Event firstMessage =
                    assertEvent(firstAssistant, 0, "message", true);

            assertEquals(4, firstMessage.content().size());

            assertEquals(
                    "MinecraftにはJava EditionとBedrock Editionの2つがある。それぞれを調べる。時間がかかりそうなので、先にユーザーに説明する。",
                    text(firstMessage.content().get(0))
            );

            // 最初のDraft
            TrainingData.Content firstDraft =
                    firstMessage.content().get(1);

            assertEquals("draft", firstDraft.type());
            assertTrue(firstDraft.effectiveLoss(
                    firstMessage.effectiveLoss(firstAssistant.effectiveLoss())
            ));

            assertEquals(3, firstDraft.content().size());

            assertEquals(
                    "Minecraftの最新バージョンはエディションによって異なります。",
                    text(firstDraft.content().get(0))
            );

            assertEquals(
                    "line_break",
                    firstDraft.content().get(1).type()
            );

            assertEquals(
                    "最新の情報を調べますので少々お待ちください。",
                    text(firstDraft.content().get(2))
            );

            assertEquals(
                    "問題なさそうだ。これを送る。",
                    text(firstMessage.content().get(2))
            );

            assertEquals(
                    "draft_push",
                    firstMessage.content().get(3).type()
            );

            // Java Editionの検索
            TrainingData.Event javaSearch =
                    assertEvent(firstAssistant, 1, "search", true);

            assertEquals(
                    "Minecraft Java Edition 最新バージョン",
                    text(javaSearch.content().getFirst())
            );

            // Java Editionの検索結果
            TrainingData.Event javaSearchResult =
                    assertEvent(firstAssistant, 2, "search_result", false);

            assertEquals(
                    "Minecraft Java Editionの最新バージョンは26.3です。",
                    text(javaSearchResult.content().getFirst())
            );

            // 検索途中のAssistant Message
            TrainingData.Event middleMessage =
                    assertEvent(firstAssistant, 3, "message", true);

            assertEquals(
                    "Java Editionの最新バージョンは26.3。Bedrock Editionも調べる。",
                    text(middleMessage.content().getFirst())
            );

            // Bedrock Editionの検索
            TrainingData.Event bedrockSearch =
                    assertEvent(firstAssistant, 4, "search", true);

            assertEquals(
                    "Minecraft Bedrock Edition 最新バージョン",
                    text(bedrockSearch.content().getFirst())
            );

            // Bedrock Editionの検索結果
            TrainingData.Event bedrockSearchResult =
                    assertEvent(firstAssistant, 5, "search_result", false);

            assertEquals(
                    "Minecraft Bedrock Editionの最新バージョンは26.65です。",
                    text(bedrockSearchResult.content().getFirst())
            );

            // 最後のAssistant Message
            TrainingData.Event finalMessage =
                    assertEvent(firstAssistant, 6, "message", true);

            List<TrainingData.Content> finalContent =
                    finalMessage.content();

            assertEquals(7, finalContent.size());

            assertEquals(
                    "Java Editionの最新バージョンは26.3、Bedrock Editionは26.65のようだ。下書きをする。",
                    text(finalContent.get(0))
            );

            // 修正前のDraft
            TrainingData.Content incorrectDraft = finalContent.get(1);

            assertEquals("draft", incorrectDraft.type());
            assertEquals(3, incorrectDraft.content().size());

            assertEquals(
                    "Java Edition(Java版)の最新バージョンは26.3、Bedrock Edition(統合版)の最新バージョンは26...65です。",
                    text(incorrectDraft.content().get(2))
            );

            assertEquals(
                    "おや、.が多すぎる。修正しよう。",
                    text(finalContent.get(2))
            );

            // 修正後のDraft
            TrainingData.Content correctedDraft = finalContent.get(3);

            assertEquals("draft", correctedDraft.type());
            assertEquals(3, correctedDraft.content().size());

            assertEquals(
                    "Java Edition(Java版)の最新バージョンは26.3、Bedrock Edition(統合版)の最新バージョンは26.65です。",
                    text(correctedDraft.content().get(2))
            );

            assertEquals(
                    "問題なさそうだ。これで決定とする。",
                    text(finalContent.get(4))
            );

            assertEquals(
                    "draft_push",
                    finalContent.get(5).type()
            );

            assertEquals(
                    "完了。",
                    text(finalContent.get(6))
            );

            // 2番目のUser Turn
            TrainingData.Event secondUserMessage =
                    assertEvent(turns.get(2), 0, "message", false);

            assertEquals(
                    "現在時刻は？",
                    text(secondUserMessage.content().getFirst())
            );

            // 2番目のAssistant Turn
            TrainingData.Turn secondAssistant = turns.get(3);

            assertEquals(3, secondAssistant.events().size());

            // Consoleリクエスト
            TrainingData.Event console =
                    assertEvent(secondAssistant, 0, "console", true);

            assertEquals(
                    "getNowTime",
                    text(console.content().getFirst())
            );

            // Console結果
            TrainingData.Event consoleResult =
                    assertEvent(secondAssistant, 1, "console_result", false);

            assertEquals(
                    "15:37:55",
                    text(consoleResult.content().getFirst())
            );

            // 時刻を回答するMessage
            TrainingData.Event timeMessage =
                    assertEvent(secondAssistant, 2, "message", true);

            assertEquals(2, timeMessage.content().size());

            TrainingData.Content timeDraft =
                    timeMessage.content().getFirst();

            assertEquals("draft", timeDraft.type());
            assertEquals(1, timeDraft.content().size());

            assertEquals(
                    "現在時刻は 15時37分です。",
                    text(timeDraft.content().getFirst())
            );

            assertEquals(
                    "draft_push",
                    timeMessage.content().get(1).type()
            );

            // 1レコードを最後まで読み込んだことを確認
            assertNull(loader.readNext());
        }
    }

    private static TrainingData.Event assertEvent(
            TrainingData.Turn turn,
            int index,
            String expectedType,
            boolean expectedLoss
    ) {

        TrainingData.Event event = turn.events().get(index);

        assertEquals(expectedType, event.type());

        assertEquals(
                expectedLoss,
                event.effectiveLoss(turn.effectiveLoss())
        );

        return event;
    }

    private static String text(TrainingData.Content content) {

        assertEquals("text", content.type());

        return content.value();
    }
}
