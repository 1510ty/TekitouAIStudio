package com.mc1510ty.TekitouAIStudio.transformer.training.data;

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

public final class TrainingDataLoader implements AutoCloseable {

    private final BufferedReader reader;
    private final JsonFactory jsonFactory;

    private long lineNumber = 0;
    private boolean closed = false;

    public TrainingDataLoader(Path path) throws IOException {

        Objects.requireNonNull(path, "path");

        reader = Files.newBufferedReader(
                path,
                StandardCharsets.UTF_8
        );

        jsonFactory = new JsonFactory();
    }

    /**
     * JSONLから次の1レコードを読み込む。
     *
     * @return TrainingData。ファイル終端ならnull。
     */
    public TrainingData readNext() throws IOException {

        if (closed) {
            throw new IOException(
                    "TrainingDataLoaderは閉じられています"
            );
        }

        String line;

        while ((line = reader.readLine()) != null) {

            lineNumber++;

            if (line.isBlank()) {
                continue;
            }

            // UTF-8 BOMへの対応
            if (lineNumber == 1 && line.startsWith("\uFEFF")) {
                line = line.substring(1);
            }

            try (JsonParser parser =
                         jsonFactory.createParser(line)) {

                if (parser.nextToken() != JsonToken.START_OBJECT) {
                    throw new IOException(
                            "JSONのルートはObjectである必要があります"
                    );
                }

                TrainingData data = readRecord(parser);

                // 1行にJSONが複数存在しないか確認
                if (parser.nextToken() != null) {
                    throw new IOException(
                            "1行に複数のJSON値が存在します"
                    );
                }

                return data;

            } catch (IOException e) {

                throw new IOException(
                        "JSONL " + lineNumber
                                + "行目: " + e.getMessage(),
                        e
                );

            } catch (IllegalArgumentException | NullPointerException e) {

                throw new IOException(
                        "JSONL " + lineNumber
                                + "行目: データ構造が不正です: "
                                + e.getMessage(),
                        e
                );
            }
        }

        return null;
    }

    /**
     * ルートレコードを解析する。
     */
    private TrainingData readRecord(
            JsonParser parser
    ) throws IOException {

        String recordType = null;

        Boolean documentLoss = null;
        boolean hasDocumentLoss = false;

        List<TrainingData.Content> content = null;
        List<TrainingData.Turn> turns = null;

        JsonToken token;

        while ((token = parser.nextToken()) != JsonToken.END_OBJECT) {

            if (token == null) {
                throw new IOException(
                        "JSONが途中で終了しています"
                );
            }

            if (token != JsonToken.FIELD_NAME) {
                throw new IOException(
                        "不正なJSONフィールドです"
                );
            }

            String field = parser.currentName();
            JsonToken valueToken = nextValueToken(parser, field);

            switch (field) {

                case "record_type" ->
                        recordType = readString(parser, valueToken);

                case "loss" -> {
                    documentLoss = readNullableBoolean(
                            parser,
                            valueToken
                    );
                    hasDocumentLoss = true;
                }

                case "content" ->
                        content = readContentArray(parser, valueToken);

                case "turns" ->
                        turns = readTurnArray(parser, valueToken);

                default -> parser.skipChildren();
            }
        }

        if (recordType == null) {
            throw new IOException(
                    "record_typeが指定されていません"
            );
        }

        return switch (recordType) {

            case "document" -> {

                if (content == null) {
                    throw new IOException(
                            "Documentにcontentがありません"
                    );
                }

                if (turns != null) {
                    throw new IOException(
                            "Documentにturnsは指定できません"
                    );
                }

                yield new TrainingData.Document(
                        documentLoss,
                        content
                );
            }

            case "conversation" -> {

                if (turns == null) {
                    throw new IOException(
                            "Conversationにturnsがありません"
                    );
                }

                if (hasDocumentLoss || content != null) {
                    throw new IOException(
                            "ConversationにDocument用の項目があります"
                    );
                }

                yield new TrainingData.Conversation(turns);
            }

            default -> throw new IOException(
                    "未対応のrecord_type: " + recordType
            );
        };
    }

    /**
     * Turn配列を解析する。
     */
    private List<TrainingData.Turn> readTurnArray(
            JsonParser parser,
            JsonToken token
    ) throws IOException {

        requireArray(token, "turns");

        List<TrainingData.Turn> turns = new ArrayList<>();

        while (true) {

            JsonToken next = parser.nextToken();

            if (next == JsonToken.END_ARRAY) {
                break;
            }

            if (next == null) {
                throw new IOException(
                        "turnsが途中で終了しています"
                );
            }

            if (next != JsonToken.START_OBJECT) {
                throw new IOException(
                        "turnsの要素はObjectである必要があります"
                );
            }

            turns.add(readTurn(parser));
        }

        return turns;
    }

    /**
     * Turnを解析する。
     *
     * lossは省略可能。
     */
    private TrainingData.Turn readTurn(
            JsonParser parser
    ) throws IOException {

        String role = null;
        Boolean loss = null;

        List<TrainingData.Event> events = null;

        JsonToken token;

        while ((token = parser.nextToken()) != JsonToken.END_OBJECT) {

            if (token == null) {
                throw new IOException(
                        "Turnが途中で終了しています"
                );
            }

            if (token != JsonToken.FIELD_NAME) {
                throw new IOException(
                        "不正なTurnフィールドです"
                );
            }

            String field = parser.currentName();
            JsonToken valueToken = nextValueToken(parser, field);

            switch (field) {

                case "role" ->
                        role = readString(parser, valueToken);

                case "loss" ->
                        loss = readNullableBoolean(parser, valueToken);

                case "events" ->
                        events = readEventArray(parser, valueToken);

                default -> parser.skipChildren();
            }
        }

        if (role == null || events == null) {
            throw new IOException(
                    "Turnに必要な項目がありません"
            );
        }

        return new TrainingData.Turn(
                role,
                loss,
                events
        );
    }

    /**
     * Event配列を解析する。
     */
    private List<TrainingData.Event> readEventArray(
            JsonParser parser,
            JsonToken token
    ) throws IOException {

        requireArray(token, "events");

        List<TrainingData.Event> events = new ArrayList<>();

        while (true) {

            JsonToken next = parser.nextToken();

            if (next == JsonToken.END_ARRAY) {
                break;
            }

            if (next == null) {
                throw new IOException(
                        "eventsが途中で終了しています"
                );
            }

            if (next != JsonToken.START_OBJECT) {
                throw new IOException(
                        "eventsの要素はObjectである必要があります"
                );
            }

            events.add(readEvent(parser));
        }

        return events;
    }

    /**
     * Eventを解析する。
     *
     * lossは省略可能。
     */
    private TrainingData.Event readEvent(
            JsonParser parser
    ) throws IOException {

        String type = null;
        Boolean loss = null;

        List<TrainingData.Content> content = null;

        JsonToken token;

        while ((token = parser.nextToken()) != JsonToken.END_OBJECT) {

            if (token == null) {
                throw new IOException(
                        "Eventが途中で終了しています"
                );
            }

            if (token != JsonToken.FIELD_NAME) {
                throw new IOException(
                        "不正なEventフィールドです"
                );
            }

            String field = parser.currentName();
            JsonToken valueToken = nextValueToken(parser, field);

            switch (field) {

                case "type" ->
                        type = readString(parser, valueToken);

                case "loss" ->
                        loss = readNullableBoolean(parser, valueToken);

                case "content" ->
                        content = readContentArray(parser, valueToken);

                default -> parser.skipChildren();
            }
        }

        if (type == null || content == null) {
            throw new IOException(
                    "Eventに必要な項目がありません"
            );
        }

        return new TrainingData.Event(
                type,
                loss,
                content
        );
    }

    /**
     * Content配列を解析する。
     */
    private List<TrainingData.Content> readContentArray(
            JsonParser parser,
            JsonToken token
    ) throws IOException {

        requireArray(token, "content");

        List<TrainingData.Content> contents = new ArrayList<>();

        while (true) {

            JsonToken next = parser.nextToken();

            if (next == JsonToken.END_ARRAY) {
                break;
            }

            if (next == null) {
                throw new IOException(
                        "contentが途中で終了しています"
                );
            }

            if (next != JsonToken.START_OBJECT) {
                throw new IOException(
                        "contentの要素はObjectである必要があります"
                );
            }

            contents.add(readContent(parser));
        }

        return contents;
    }

    /**
     * Contentを解析する。
     *
     * draftの場合は内部のContentを再帰的に解析する。
     */
    private TrainingData.Content readContent(
            JsonParser parser
    ) throws IOException {

        String type = null;
        String value = null;

        Boolean loss = null;

        List<TrainingData.Content> nestedContent = null;

        JsonToken token;

        while ((token = parser.nextToken()) != JsonToken.END_OBJECT) {

            if (token == null) {
                throw new IOException(
                        "Contentが途中で終了しています"
                );
            }

            if (token != JsonToken.FIELD_NAME) {
                throw new IOException(
                        "不正なContentフィールドです"
                );
            }

            String field = parser.currentName();
            JsonToken valueToken = nextValueToken(parser, field);

            switch (field) {

                case "type" ->
                        type = readString(parser, valueToken);

                case "value" ->
                        value = readNullableString(parser, valueToken);

                case "loss" ->
                        loss = readNullableBoolean(parser, valueToken);

                case "content" ->
                        nestedContent = readContentArray(
                                parser,
                                valueToken
                        );

                default -> parser.skipChildren();
            }
        }

        if (type == null) {
            throw new IOException(
                    "Contentにtypeがありません"
            );
        }

        if (type.equals("draft")) {

            if (nestedContent == null) {
                throw new IOException(
                        "draftにcontentがありません"
                );
            }

            if (value != null) {
                throw new IOException(
                        "draftにvalueは指定できません"
                );
            }

        } else if (nestedContent != null && !nestedContent.isEmpty()) {

            throw new IOException(
                    type + "型Contentには入れ子のcontentを指定できません"
            );
        }

        if (nestedContent == null) {
            nestedContent = List.of();
        }

        try {
            return new TrainingData.Content(
                    type,
                    value,
                    loss,
                    nestedContent
            );

        } catch (IllegalArgumentException | NullPointerException e) {

            throw new IOException(
                    "Contentの構造が不正です: " + e.getMessage(),
                    e
            );
        }
    }

    /**
     * 次のフィールド値を取得する。
     */
    private JsonToken nextValueToken(
            JsonParser parser,
            String field
    ) throws IOException {

        JsonToken token = parser.nextToken();

        if (token == null) {
            throw new IOException(
                    field + "の値がありません"
            );
        }

        return token;
    }

    /**
     * 必須文字列を取得する。
     */
    private String readString(
            JsonParser parser,
            JsonToken token
    ) throws IOException {

        if (token != JsonToken.VALUE_STRING) {
            throw new IOException(
                    "文字列が必要ですが、"
                            + token + "が指定されました"
            );
        }

        return parser.getText();
    }

    /**
     * nullを許可する文字列を取得する。
     */
    private String readNullableString(
            JsonParser parser,
            JsonToken token
    ) throws IOException {

        if (token == JsonToken.VALUE_NULL) {
            return null;
        }

        return readString(parser, token);
    }

    /**
     * nullを許可するBooleanを取得する。
     */
    private Boolean readNullableBoolean(
            JsonParser parser,
            JsonToken token
    ) throws IOException {

        if (token == JsonToken.VALUE_NULL) {
            return null;
        }

        return switch (token) {

            case VALUE_TRUE -> true;
            case VALUE_FALSE -> false;

            default -> throw new IOException(
                    "Booleanが必要ですが、"
                            + token + "が指定されました"
            );
        };
    }

    /**
     * Array型であることを確認する。
     */
    private void requireArray(
            JsonToken token,
            String name
    ) throws IOException {

        if (token != JsonToken.START_ARRAY) {
            throw new IOException(
                    name + "はArrayである必要があります"
            );
        }
    }

    public long getLineNumber() {
        return lineNumber;
    }

    @Override
    public void close() throws IOException {

        if (!closed) {
            closed = true;
            reader.close();
        }
    }
}