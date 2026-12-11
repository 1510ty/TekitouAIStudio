package com.mc1510ty.TekitouAIStudio.CustomScalarLSTM;

import com.mc1510ty.TekitouAIStudio.training.encoding.EncodedSequence;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.PriorityBlockingQueue;
import java.util.concurrent.TimeUnit;

/**
 * Trains independent sequences in parallel.
 *
 * Sequence-level forward/backward passes are parallelized.
 * Optimizer updates are performed once per completed batch.
 */
public final class ParallelSequenceTrainer implements AutoCloseable {

    private final ScalarLanguageModel model;
    private final ExecutorService executor;
    private final int workerCount;

    private boolean closed;


    public ParallelSequenceTrainer(
            ScalarLanguageModel model,
            int workerCount
    ) {
        this.model = Objects.requireNonNull(model, "model");

        if (workerCount <= 0) {
            throw new IllegalArgumentException(
                    "workerCount must be positive"
            );
        }

        this.workerCount = workerCount;
        this.executor = Executors.newFixedThreadPool(workerCount);
    }

    /**
     * Trains one mini-batch.
     *
     * Longer sequences are scheduled first.
     * Workers dynamically retrieve the next available sequence.
     */
    public BatchResult trainBatch(
            List<EncodedSequence> sequences,
            double learningRate,
            double maxGradientNorm
    ) {
        if (closed) {
            throw new IllegalStateException("Trainer is closed");
        }

        Objects.requireNonNull(sequences, "sequences");

        if (!(learningRate > 0.0) || !Double.isFinite(learningRate)) {
            throw new IllegalArgumentException("Invalid learning rate");
        }

        if (!(maxGradientNorm > 0.0)
                || !Double.isFinite(maxGradientNorm)) {
            throw new IllegalArgumentException("Invalid maximum gradient norm");
        }

        if (sequences.isEmpty()) {
            return new BatchResult(0.0, 0, 0);
        }

        Comparator<SequenceTask> comparator =
                Comparator.comparingInt(
                                (SequenceTask task) -> task.sequence().length()
                        ).reversed()
                        .thenComparingInt(SequenceTask::index);

        PriorityBlockingQueue<SequenceTask> queue =
                new PriorityBlockingQueue<>(
                        sequences.size(),
                        comparator
                );

        for (int i = 0; i < sequences.size(); i++) {

            EncodedSequence sequence = Objects.requireNonNull(
                    sequences.get(i),
                    "sequences[" + i + "]"
            );

            // 学習対象トークンがないSequenceは投入しない
            if (countSupervisedTokens(sequence) == 0) {
                continue;
            }

            queue.add(new SequenceTask(i, sequence));
        }

        if (queue.isEmpty()) {
            return new BatchResult(0.0, 0, 0);
        }

        int activeWorkers = Math.min(
                workerCount,
                queue.size()
        );

        List<Future<ScalarLanguageModel.GradientAccumulator>> futures =
                new ArrayList<>(activeWorkers);

        for (int i = 0; i < activeWorkers; i++) {

            futures.add(executor.submit(() -> {

                ScalarLanguageModel.GradientAccumulator localAccumulator =
                        model.newGradientAccumulator();

                while (!Thread.currentThread().isInterrupted()) {

                    SequenceTask task = queue.poll();

                    if (task == null) {
                        break;
                    }

                    localAccumulator.add(
                            model.computeGradients(task.sequence())
                    );
                }

                return localAccumulator;
            }));
        }

        ScalarLanguageModel.GradientAccumulator accumulator = null;

        try {

            for (int i = 0; i < futures.size(); i++) {

                ScalarLanguageModel.GradientAccumulator workerAccumulator =
                        futures.get(i).get();

                futures.set(i, null);

                if (accumulator == null) {
                    accumulator = workerAccumulator;
                } else {
                    accumulator.merge(workerAccumulator);
                }
            }

        } catch (InterruptedException e) {

            cancelAll(futures);
            Thread.currentThread().interrupt();

            throw new IllegalStateException(
                    "Parallel training was interrupted",
                    e
            );

        } catch (ExecutionException e) {

            cancelAll(futures);

            Throwable cause = e.getCause();

            if (cause instanceof RuntimeException runtimeException) {
                throw runtimeException;
            }

            if (cause instanceof Error error) {
                throw error;
            }

            throw new IllegalStateException(
                    "A training worker failed",
                    cause
            );
        }

        if (accumulator == null || accumulator.targetCount() == 0) {
            return new BatchResult(0.0, 0, 0);
        }

        long targetCount = accumulator.targetCount();
        int sequenceCount = accumulator.sequenceCount();

        if (targetCount == 0) {
            return new BatchResult(0.0, 0, 0);
        }

        // 全Sequenceの勾配を集約した後、AdamWを一度だけ更新
        double meanLoss = accumulator.apply(
                learningRate,
                maxGradientNorm
        );

        return new BatchResult(
                meanLoss,
                targetCount,
                sequenceCount
        );
    }

    private static int countSupervisedTokens(
            EncodedSequence sequence
    ) {
        boolean[] mask = sequence.lossMask();

        int count = 0;

        // 次トークン予測なので位置0は対象外
        for (int i = 1; i < mask.length; i++) {
            if (mask[i]) {
                count++;
            }
        }

        return count;
    }

    private static void cancelAll(
            List<? extends Future<?>> futures
    ) {
        for (Future<?> future : futures) {
            if (future != null) {
                future.cancel(true);
            }
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }

        closed = true;
        executor.shutdown();

        try {
            if (!executor.awaitTermination(30, TimeUnit.SECONDS)) {
                executor.shutdownNow();
                executor.awaitTermination(30, TimeUnit.SECONDS);
            }

        } catch (InterruptedException e) {
            executor.shutdownNow();
            Thread.currentThread().interrupt();
        }
    }

    private record SequenceTask(
            int index,
            EncodedSequence sequence
    ) {
    }

    public record BatchResult(
            double meanLoss,
            long targetCount,
            int sequenceCount
    ) {
    }
}