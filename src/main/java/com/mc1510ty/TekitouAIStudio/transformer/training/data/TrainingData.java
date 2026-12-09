package com.mc1510ty.TekitouAIStudio.transformer.training.data;

import java.util.List;
import java.util.Objects;

/**
 * 学習データの1レコードを表す。
 *
 * Document: 事前学習用
 * Conversation: 対話学習用
 */
public sealed interface TrainingData
        permits TrainingData.Document,
        TrainingData.Conversation {

    /**
     * 事前学習用データ。
     */
    record Document(
            Boolean loss,
            List<Content> content
    ) implements TrainingData {

        public Document {
            content = immutableList(content, "content");
        }

        /**
         * DocumentのLossを解決する。
         * 既定値はtrue。
         */
        public boolean effectiveLoss() {
            return loss != null ? loss : true;
        }
    }

    /**
     * 対話学習用データ。
     */
    record Conversation(
            List<Turn> turns
    ) implements TrainingData {

        public Conversation {
            turns = immutableList(turns, "turns");
        }
    }

    /**
     * 会話内の1つのTurn。
     */
    record Turn(
            String role,
            Boolean loss,
            List<Event> events
    ) {

        public Turn {
            role = requireText(role, "role");
            events = immutableList(events, "events");
        }

        /**
         * TurnのLossを解決する。
         *
         * user: false
         * その他: true
         */
        public boolean effectiveLoss() {
            return loss != null
                    ? loss
                    : !role.equals("user");
        }
    }

    /**
     * Turn内の1つのEvent。
     */
    record Event(
            String type,
            Boolean loss,
            List<Content> content
    ) {

        public Event {
            type = requireText(type, "type");
            content = immutableList(content, "content");
        }

        /**
         * EventのLossを解決する。
         *
         * search_result / console_resultはfalse。
         * その他は親Turnから継承する。
         */
        public boolean effectiveLoss(boolean inheritedLoss) {

            if (loss != null) {
                return loss;
            }

            return switch (type) {
                case "search_result", "console_result" -> false;
                default -> inheritedLoss;
            };
        }
    }

    /**
     * テキスト・改行・下書きなどのコンテンツ。
     *
     * draftなどは内部にContentを持つ。
     */
    record Content(
            String type,
            String value,
            Boolean loss,
            List<Content> content
    ) {

        public Content {
            type = requireText(type, "type");
            content = immutableList(content, "content");

            if (type.equals("text")) {

                Objects.requireNonNull(
                        value,
                        "text content value"
                );

                if (!content.isEmpty()) {
                    throw new IllegalArgumentException(
                            "text content cannot contain nested content"
                    );
                }
            }
        }

        /**
         * 従来の3引数コンストラクタ。
         */
        public Content(
                String type,
                String value,
                Boolean loss
        ) {
            this(type, value, loss, List.of());
        }

        /**
         * ContentのLossを解決する。
         * 既定値は親からの継承。
         */
        public boolean effectiveLoss(boolean inheritedLoss) {
            return loss != null ? loss : inheritedLoss;
        }
    }

    /**
     * Listを不変リストに変換する。
     */
    private static <T> List<T> immutableList(
            List<T> source,
            String name
    ) {
        Objects.requireNonNull(source, name);
        return List.copyOf(source);
    }

    /**
     * 必須文字列の検証。
     */
    private static String requireText(
            String value,
            String name
    ) {
        Objects.requireNonNull(value, name);

        if (value.isBlank()) {
            throw new IllegalArgumentException(
                    name + " must not be blank"
            );
        }

        return value;
    }
}