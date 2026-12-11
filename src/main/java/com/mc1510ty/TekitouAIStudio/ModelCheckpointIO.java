package com.mc1510ty.TekitouAIStudio;

import com.mc1510ty.TekitouAIStudio.model.LayerType;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.Objects;
import java.util.zip.CRC32;

public final class ModelCheckpointIO {

    private static final int MAGIC = 0x54414943; // TAIC
    private static final int VERSION = 2;

    private static final int CRC_SIZE = Integer.BYTES;

    private static final int MAX_STRING_BYTES = 1_048_576;
    private static final int MAX_LAYER_COUNT = 256;
    private static final int MAX_GROUP_COUNT = 1024;
    private static final int MAX_DIMENSION = 10_000_000;

    private static final int MAX_WORKER_COUNT = 1024;
    private static final int MAX_BATCH_SIZE = 1_000_000;

    private ModelCheckpointIO() {
    }

    public static void save(
            Path path,
            Metadata metadata,
            AdamWOptimizer.Snapshot snapshot
    ) throws IOException {

        Objects.requireNonNull(path);
        Objects.requireNonNull(metadata);
        Objects.requireNonNull(snapshot);

        Path absolutePath = path.toAbsolutePath();
        Path parent = absolutePath.getParent();

        if (parent == null) {
            throw new IOException("Checkpoint parent directory is missing");
        }

        Files.createDirectories(parent);

        String prefix = absolutePath.getFileName().toString();
        if (prefix.length() < 3) {
            prefix = "tai" + prefix;
        }

        Path temporary = Files.createTempFile(parent, prefix, ".tmp");

        try {
            try (RandomAccessFile out =
                         new RandomAccessFile(temporary.toFile(), "rw")) {

                out.setLength(0);

                out.writeInt(MAGIC);
                out.writeInt(VERSION);

                writeMetadata(out, metadata);
                writeSnapshot(out, snapshot);

                long payloadEnd = out.getFilePointer();
                long checksum = calculateChecksum(out, payloadEnd);

                out.seek(payloadEnd);
                out.writeInt((int) checksum);

                out.getFD().sync();
            }

            try {
                Files.move(
                        temporary,
                        absolutePath,
                        StandardCopyOption.ATOMIC_MOVE,
                        StandardCopyOption.REPLACE_EXISTING
                );
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(
                        temporary,
                        absolutePath,
                        StandardCopyOption.REPLACE_EXISTING
                );
            }

        } finally {
            Files.deleteIfExists(temporary);
        }
    }

    public static Checkpoint load(Path path) throws IOException {

        Objects.requireNonNull(path);

        try (RandomAccessFile in =
                     new RandomAccessFile(path.toFile(), "r")) {

            if (in.length() < 12) {
                throw new IOException("Checkpoint file is too small");
            }

            int magic = in.readInt();

            if (magic != MAGIC) {
                throw new IOException("Invalid checkpoint magic");
            }

            int version = in.readInt();

            if (version < 1 || version > VERSION) {
                throw new IOException(
                        "Unsupported checkpoint version: " + version
                );
            }

            Metadata metadata = readMetadata(in, version);

            AdamWOptimizer.Snapshot snapshot = readSnapshot(in);

            long payloadEnd = in.getFilePointer();

            if (in.length() != payloadEnd + CRC_SIZE) {
                throw new IOException(
                        "Checkpoint length mismatch or trailing data"
                );
            }

            long expectedChecksum =
                    Integer.toUnsignedLong(in.readInt());

            long actualChecksum =
                    calculateChecksum(in, payloadEnd);

            if (expectedChecksum != actualChecksum) {
                throw new IOException("Checkpoint CRC32 mismatch");
            }

            return new Checkpoint(metadata, snapshot);

        } catch (IllegalArgumentException e) {

            throw new IOException("Invalid checkpoint data", e);
        }
    }

    private static void writeMetadata(
            RandomAccessFile out,
            Metadata metadata
    ) throws IOException {

        writeString(out, metadata.modelName());

        out.writeInt(metadata.vocabularySize());
        out.writeInt(metadata.embeddingSize());
        out.writeInt(metadata.hiddenSize());

        out.writeInt(metadata.layerTypes().size());
        for (LayerType type : metadata.layerTypes()) {
            out.writeInt(type.getId());
        }

        out.writeLong(metadata.modelSeed());

        writeString(out, metadata.tokenizerPath());
        writeString(out, metadata.pretrainingDataPattern());
        writeString(out, metadata.conversationDataPattern());

        out.writeInt(metadata.targetEpochs());
        out.writeDouble(metadata.learningRate());
        out.writeDouble(metadata.maxGradientNorm());
        out.writeLong(metadata.shuffleSeed());

        out.writeInt(metadata.trainingWorkerCount());
        out.writeInt(metadata.batchSize());

        out.writeInt(metadata.epoch());
        out.writeInt(metadata.phase().id());
        out.writeLong(metadata.recordsProcessed());
    }

    private static Metadata readMetadata(
            RandomAccessFile in,
            int version
    ) throws IOException {

        String modelName = readString(in);

        int vocabularySize = in.readInt();
        int embeddingSize = in.readInt();
        int hiddenSize = in.readInt();

        int layerCount = readCount(
                in,
                MAX_LAYER_COUNT,
                "layer count"
        );

        if (layerCount == 0) {
            throw new IOException("Checkpoint has no model layers");
        }

        java.util.ArrayList<LayerType> layerTypes =
                new java.util.ArrayList<>(layerCount);

        for (int i = 0; i < layerCount; i++) {
            int id = in.readInt();

            try {
                layerTypes.add(LayerType.fromId(id));
            } catch (IllegalArgumentException e) {
                throw new IOException("Unknown layer type: " + id, e);
            }
        }

        long modelSeed = in.readLong();

        String tokenizerPath = readString(in);
        String pretrainingPattern = readString(in);
        String conversationPattern = readString(in);

        int targetEpochs = in.readInt();
        double learningRate = in.readDouble();
        double maxGradientNorm = in.readDouble();
        long shuffleSeed = in.readLong();

        int trainingWorkerCount;
        int batchSize;

        if (version >= 2) {

            trainingWorkerCount = readCount(
                    in,
                    MAX_WORKER_COUNT,
                    "training worker count"
            );

            batchSize = readCount(
                    in,
                    MAX_BATCH_SIZE,
                    "batch size"
            );

        } else {

            // Version 1には学習Worker設定がないためデフォルト値を使用
            trainingWorkerCount = defaultTrainingWorkerCount();
            batchSize = Math.max(16, trainingWorkerCount * 2);
        }


        int epoch = in.readInt();

        DatasetPhase phase = DatasetPhase.fromId(in.readInt());
        long recordsProcessed = in.readLong();

        return new Metadata(
                modelName,
                vocabularySize,
                embeddingSize,
                hiddenSize,
                layerTypes,
                modelSeed,
                tokenizerPath,
                pretrainingPattern,
                conversationPattern,
                targetEpochs,
                learningRate,
                maxGradientNorm,
                shuffleSeed,
                trainingWorkerCount,
                batchSize,
                epoch,
                phase,
                recordsProcessed
        );
    }

    private static void writeSnapshot(
            RandomAccessFile out,
            AdamWOptimizer.Snapshot snapshot
    ) throws IOException {

        out.writeDouble(snapshot.weightDecay());
        out.writeDouble(snapshot.beta1());
        out.writeDouble(snapshot.beta2());
        out.writeDouble(snapshot.epsilon());
        out.writeLong(snapshot.step());

        writeMatrices(out, snapshot.parameters());
        writeVectors(out, snapshot.vectors());

        writeMatrices(out, snapshot.firstMoments());
        writeMatrices(out, snapshot.secondMoments());

        writeVectors(out, snapshot.vectorFirstMoments());
        writeVectors(out, snapshot.vectorSecondMoments());
    }

    private static AdamWOptimizer.Snapshot readSnapshot(
            RandomAccessFile in
    ) throws IOException {

        double weightDecay = in.readDouble();
        double beta1 = in.readDouble();
        double beta2 = in.readDouble();
        double epsilon = in.readDouble();
        long step = in.readLong();

        double[][][] parameters = readMatrices(in);
        double[][] vectors = readVectors(in);

        double[][][] firstMoments = readMatrices(in);
        double[][][] secondMoments = readMatrices(in);

        double[][] vectorFirstMoments = readVectors(in);
        double[][] vectorSecondMoments = readVectors(in);

        return AdamWOptimizer.Snapshot.fromSerialized(
                weightDecay,
                beta1,
                beta2,
                epsilon,
                step,
                parameters,
                vectors,
                firstMoments,
                secondMoments,
                vectorFirstMoments,
                vectorSecondMoments
        );
    }

    private static void writeMatrices(
            RandomAccessFile out,
            double[][][] matrices
    ) throws IOException {

        out.writeInt(matrices.length);

        for (double[][] matrix : matrices) {
            out.writeInt(matrix.length);

            for (double[] row : matrix) {
                out.writeInt(row.length);

                for (double value : row) {
                    out.writeDouble(value);
                }
            }
        }
    }

    private static double[][][] readMatrices(
            RandomAccessFile in
    ) throws IOException {

        int groups = readCount(
                in,
                MAX_GROUP_COUNT,
                "matrix group count"
        );

        ensureAvailable(in, (long) groups * Integer.BYTES);

        double[][][] result = new double[groups][][];

        for (int g = 0; g < groups; g++) {
            int rows = readCount(
                    in,
                    MAX_DIMENSION,
                    "matrix row count"
            );

            ensureAvailable(in, (long) rows * Integer.BYTES);

            result[g] = new double[rows][];

            for (int r = 0; r < rows; r++) {
                int columns = readCount(
                        in,
                        MAX_DIMENSION,
                        "matrix column count"
                );

                ensureAvailable(in, (long) columns * Double.BYTES);

                result[g][r] = new double[columns];

                for (int c = 0; c < columns; c++) {
                    result[g][r][c] = in.readDouble();
                }
            }
        }

        return result;
    }

    private static void writeVectors(
            RandomAccessFile out,
            double[][] vectors
    ) throws IOException {

        out.writeInt(vectors.length);

        for (double[] vector : vectors) {
            out.writeInt(vector.length);

            for (double value : vector) {
                out.writeDouble(value);
            }
        }
    }

    private static double[][] readVectors(
            RandomAccessFile in
    ) throws IOException {

        int groups = readCount(
                in,
                MAX_GROUP_COUNT,
                "vector group count"
        );

        ensureAvailable(in, (long) groups * Integer.BYTES);

        double[][] result = new double[groups][];

        for (int g = 0; g < groups; g++) {
            int length = readCount(
                    in,
                    MAX_DIMENSION,
                    "vector length"
            );

            ensureAvailable(in, (long) length * Double.BYTES);

            result[g] = new double[length];

            for (int i = 0; i < length; i++) {
                result[g][i] = in.readDouble();
            }
        }

        return result;
    }

    private static void writeString(
            RandomAccessFile out,
            String value
    ) throws IOException {

        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);

        if (bytes.length > MAX_STRING_BYTES) {
            throw new IOException("Checkpoint string is too long");
        }

        out.writeInt(bytes.length);
        out.write(bytes);
    }

    private static String readString(
            RandomAccessFile in
    ) throws IOException {

        int length = readCount(
                in,
                MAX_STRING_BYTES,
                "string length"
        );

        ensureAvailable(in, length);

        byte[] bytes = new byte[length];
        in.readFully(bytes);

        return new String(bytes, StandardCharsets.UTF_8);
    }

    private static int readCount(
            RandomAccessFile in,
            int maximum,
            String name
    ) throws IOException {

        int value = in.readInt();

        if (value < 0 || value > maximum) {
            throw new IOException("Invalid " + name + ": " + value);
        }

        return value;
    }

    private static void ensureAvailable(
            RandomAccessFile in,
            long requiredBytes
    ) throws IOException {

        long remaining = in.length()
                - CRC_SIZE
                - in.getFilePointer();

        if (requiredBytes < 0 || requiredBytes > remaining) {
            throw new IOException("Unexpected end of checkpoint data");
        }
    }

    private static long calculateChecksum(
            RandomAccessFile file,
            long length
    ) throws IOException {

        long originalPosition = file.getFilePointer();

        CRC32 crc = new CRC32();
        byte[] buffer = new byte[64 * 1024];

        file.seek(0);

        long remaining = length;

        while (remaining > 0) {
            int count = (int) Math.min(buffer.length, remaining);

            file.readFully(buffer, 0, count);
            crc.update(buffer, 0, count);

            remaining -= count;
        }

        file.seek(originalPosition);

        return crc.getValue();
    }

    public record Metadata(
            String modelName,
            int vocabularySize,
            int embeddingSize,
            int hiddenSize,
            List<LayerType> layerTypes,
            long modelSeed,
            String tokenizerPath,
            String pretrainingDataPattern,
            String conversationDataPattern,
            int targetEpochs,
            double learningRate,
            double maxGradientNorm,
            long shuffleSeed,
            int trainingWorkerCount,
            int batchSize,
            int epoch,
            DatasetPhase phase,
            long recordsProcessed
    ) {
        public Metadata {
            Objects.requireNonNull(modelName);
            Objects.requireNonNull(layerTypes);
            Objects.requireNonNull(tokenizerPath);
            Objects.requireNonNull(pretrainingDataPattern);
            Objects.requireNonNull(conversationDataPattern);
            Objects.requireNonNull(phase);

            layerTypes = List.copyOf(layerTypes);

            if (modelName.isBlank()
                    || tokenizerPath.isBlank()
                    || pretrainingDataPattern.isBlank()
                    || conversationDataPattern.isBlank()
                    || vocabularySize <= 0
                    || embeddingSize <= 0
                    || hiddenSize <= 0
                    || layerTypes.isEmpty()
                    || targetEpochs <= 0
                    || !(learningRate > 0.0)
                    || !Double.isFinite(learningRate)
                    || !(maxGradientNorm > 0.0)
                    || !Double.isFinite(maxGradientNorm)
                    || epoch < 0
                    || epoch > targetEpochs
                    || recordsProcessed < 0
                    || trainingWorkerCount <= 0
                    || trainingWorkerCount > MAX_WORKER_COUNT
                    || batchSize <= 0
                    || batchSize > MAX_BATCH_SIZE){
                throw new IllegalArgumentException(
                        "Invalid checkpoint metadata"
                );
            }

            if (phase == DatasetPhase.COMPLETE
                    && epoch != targetEpochs) {
                throw new IllegalArgumentException(
                        "Completed checkpoint has an invalid epoch"
                );
            }

            if (phase != DatasetPhase.COMPLETE
                    && epoch >= targetEpochs) {
                throw new IllegalArgumentException(
                        "Checkpoint epoch exceeds training target"
                );
            }
        }
    }

    public record Checkpoint(
            Metadata metadata,
            AdamWOptimizer.Snapshot optimizerSnapshot
    ) {
        public Checkpoint {
            Objects.requireNonNull(metadata);
            Objects.requireNonNull(optimizerSnapshot);
        }
    }

    public enum DatasetPhase {
        PRETRAINING(1),
        CONVERSATION(2),
        COMPLETE(3);

        private final int id;

        DatasetPhase(int id) {
            this.id = id;
        }

        public int id() {
            return id;
        }

        public static DatasetPhase fromId(int id) {
            for (DatasetPhase phase : values()) {
                if (phase.id == id) {
                    return phase;
                }
            }

            throw new IllegalArgumentException(
                    "Unknown dataset phase: " + id
            );
        }
    }

    private static int defaultTrainingWorkerCount() {
        return Math.max(
                1,
                Math.min(
                        Runtime.getRuntime().availableProcessors(),
                        12
                )
        );
    }
}