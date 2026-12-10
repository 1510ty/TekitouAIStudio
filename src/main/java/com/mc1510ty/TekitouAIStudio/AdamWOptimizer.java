
package com.mc1510ty.TekitouAIStudio;

import java.util.Arrays;
import java.util.Objects;

public final class AdamWOptimizer {

    private final double beta1;
    private final double beta2;
    private final double epsilon;

    private final double[][][] parameters;
    private final double[][] vectors;

    private final double[][][] firstMoments;
    private final double[][][] secondMoments;

    private final double[][] vectorFirstMoments;
    private final double[][] vectorSecondMoments;

    private final double weightDecay;

    private long step;

    public AdamWOptimizer(
            double[][][] parameters,
            double[][] vectors,
            double weightDecay
    ) {
        this(
                parameters,
                vectors,
                weightDecay,
                0.9,
                0.999,
                1.0e-8
        );
    }

    public AdamWOptimizer(
            double[][][] parameters,
            double[][] vectors,
            double weightDecay,
            double beta1,
            double beta2,
            double epsilon
    ) {
        Objects.requireNonNull(parameters);
        Objects.requireNonNull(vectors);

        if (weightDecay < 0.0 || !Double.isFinite(weightDecay)) {
            throw new IllegalArgumentException("Invalid weight decay");
        }

        this.parameters = parameters.clone();
        this.vectors = vectors.clone();
        this.weightDecay = weightDecay;

        firstMoments = createMatrixLike(this.parameters);
        secondMoments = createMatrixLike(this.parameters);

        vectorFirstMoments = createVectorLike(this.vectors);
        vectorSecondMoments = createVectorLike(this.vectors);

        if (!(beta1 >= 0.0 && beta1 < 1.0)
                || !(beta2 >= 0.0 && beta2 < 1.0)
                || !(epsilon > 0.0)
                || !Double.isFinite(epsilon)) {
            throw new IllegalArgumentException("Invalid AdamW parameters");
        }

        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
    }

    public void update(
            double[][][] gradients,
            double[][] vectorGradients,
            double learningRate,
            double gradientScale
    ) {
        if (!(learningRate > 0.0) || !Double.isFinite(learningRate)) {
            throw new IllegalArgumentException("Invalid learning rate");
        }

        if (!(gradientScale >= 0.0 && gradientScale <= 1.0)) {
            throw new IllegalArgumentException("Invalid gradient scale");
        }

        validateShapes(gradients, vectorGradients);

        step++;

        double bias1 = 1.0 - Math.pow(beta1, step);
        double bias2 = 1.0 - Math.pow(beta2, step);

        // Matrix parameters
        for (int g = 0; g < parameters.length; g++) {
            for (int i = 0; i < parameters[g].length; i++) {
                for (int j = 0; j < parameters[g][i].length; j++) {

                    double gradient = gradients[g][i][j] * gradientScale;

                    double m = firstMoments[g][i][j] =
                            beta1 * firstMoments[g][i][j]
                                    + (1.0 - beta1) * gradient;

                    double v = secondMoments[g][i][j] =
                            beta2 * secondMoments[g][i][j]
                                    + (1.0 - beta2) * gradient * gradient;

                    double mHat = m / bias1;
                    double vHat = v / bias2;

                    double update = mHat / (Math.sqrt(vHat) + epsilon);

                    double parameter = parameters[g][i][j];

                    // Decoupled Weight Decay
                    parameters[g][i][j] =
                            parameter - learningRate *
                                    (update + weightDecay * parameter);
                }
            }
        }

        // Vector parameters (biases: no weight decay)
        for (int g = 0; g < vectors.length; g++) {
            for (int i = 0; i < vectors[g].length; i++) {

                double gradient = vectorGradients[g][i] * gradientScale;

                double m = vectorFirstMoments[g][i] =
                        beta1 * vectorFirstMoments[g][i]
                                + (1.0 - beta1) * gradient;

                double v = vectorSecondMoments[g][i] =
                        beta2 * vectorSecondMoments[g][i]
                                + (1.0 - beta2) * gradient * gradient;

                double mHat = m / bias1;
                double vHat = v / bias2;

                vectors[g][i] -= learningRate *
                        mHat / (Math.sqrt(vHat) + epsilon);
            }
        }
    }

    long getStep() {
        return step;
    }

    public Snapshot snapshot() {
        return new Snapshot(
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

    public void restore(Snapshot snapshot) {
        Objects.requireNonNull(snapshot, "snapshot");

        if (Double.compare(weightDecay, snapshot.weightDecay) != 0
                || Double.compare(beta1, snapshot.beta1) != 0
                || Double.compare(beta2, snapshot.beta2) != 0
                || Double.compare(epsilon, snapshot.epsilon) != 0) {
            throw new IllegalArgumentException(
                    "Optimizer configuration mismatch"
            );
        }

        if (snapshot.step < 0) {
            throw new IllegalArgumentException(
                    "Invalid optimizer step"
            );
        }

        // 復元前に全配列の形状を検証
        validateShapes(snapshot.parameters, snapshot.vectors);

        validateShapes(
                snapshot.firstMoments,
                snapshot.vectorFirstMoments
        );

        validateShapes(
                snapshot.secondMoments,
                snapshot.vectorSecondMoments
        );

        validateFinite(snapshot.parameters, snapshot.vectors);
        validateFinite(snapshot.firstMoments, snapshot.vectorFirstMoments);
        validateFinite(snapshot.secondMoments, snapshot.vectorSecondMoments);

        // モデルパラメータ
        copyInto(snapshot.parameters, parameters);
        copyInto(snapshot.vectors, vectors);

        // AdamWの内部状態
        copyInto(snapshot.firstMoments, firstMoments);
        copyInto(snapshot.secondMoments, secondMoments);
        copyInto(snapshot.vectorFirstMoments, vectorFirstMoments);
        copyInto(snapshot.vectorSecondMoments, vectorSecondMoments);

        step = snapshot.step;
    }

    void reset() {
        clear(firstMoments);
        clear(secondMoments);
        clear(vectorFirstMoments);
        clear(vectorSecondMoments);
        step = 0;
    }

    private void validateShapes(
            double[][][] gradients,
            double[][] vectorGradients
    ) {
        Objects.requireNonNull(gradients);
        Objects.requireNonNull(vectorGradients);

        if (gradients.length != parameters.length
                || vectorGradients.length != vectors.length) {
            throw new IllegalArgumentException("Gradient group mismatch");
        }

        for (int g = 0; g < parameters.length; g++) {
            if (gradients[g].length != parameters[g].length) {
                throw new IllegalArgumentException("Matrix shape mismatch");
            }

            for (int i = 0; i < parameters[g].length; i++) {
                if (gradients[g][i].length != parameters[g][i].length) {
                    throw new IllegalArgumentException("Matrix row mismatch");
                }
            }
        }

        for (int g = 0; g < vectors.length; g++) {
            if (vectorGradients[g].length != vectors[g].length) {
                throw new IllegalArgumentException("Vector shape mismatch");
            }
        }
    }

    private static double[][][] createMatrixLike(double[][][] source) {
        double[][][] result = new double[source.length][][];

        for (int g = 0; g < source.length; g++) {
            result[g] = new double[source[g].length][];

            for (int i = 0; i < source[g].length; i++) {
                result[g][i] = new double[source[g][i].length];
            }
        }

        return result;
    }

    private static double[][] createVectorLike(double[][] source) {
        double[][] result = new double[source.length][];

        for (int i = 0; i < source.length; i++) {
            result[i] = new double[source[i].length];
        }

        return result;
    }

    private static void clear(double[][][] values) {
        for (double[][] matrix : values) {
            for (double[] row : matrix) {
                Arrays.fill(row, 0.0);
            }
        }
    }

    private static void clear(double[][] values) {
        for (double[] vector : values) {
            Arrays.fill(vector, 0.0);
        }
    }

    private static double[][][] copyOf(double[][][] source) {
        double[][][] result = new double[source.length][][];

        for (int i = 0; i < source.length; i++) {
            result[i] = new double[source[i].length][];

            for (int j = 0; j < source[i].length; j++) {
                result[i][j] = source[i][j].clone();
            }
        }

        return result;
    }

    private static double[][] copyOf(double[][] source) {
        double[][] result = new double[source.length][];

        for (int i = 0; i < source.length; i++) {
            result[i] = source[i].clone();
        }

        return result;
    }

    private static void copyInto(
            double[][][] source,
            double[][][] destination
    ) {
        for (int i = 0; i < source.length; i++) {
            for (int j = 0; j < source[i].length; j++) {
                System.arraycopy(
                        source[i][j],
                        0,
                        destination[i][j],
                        0,
                        source[i][j].length
                );
            }
        }
    }

    private static void copyInto(
            double[][] source,
            double[][] destination
    ) {
        for (int i = 0; i < source.length; i++) {
            System.arraycopy(
                    source[i],
                    0,
                    destination[i],
                    0,
                    source[i].length
            );
        }
    }

    private static void validateFinite(
            double[][][] matrices,
            double[][] vectors
    ) {
        for (double[][] matrix : matrices) {
            for (double[] row : matrix) {
                for (double value : row) {
                    if (!Double.isFinite(value)) {
                        throw new IllegalArgumentException(
                                "Snapshot contains non-finite matrix values"
                        );
                    }
                }
            }
        }

        for (double[] vector : vectors) {
            for (double value : vector) {
                if (!Double.isFinite(value)) {
                    throw new IllegalArgumentException(
                            "Snapshot contains non-finite vector values"
                    );
                }
            }
        }
    }
    public static final class Snapshot {

        private final double weightDecay;
        private final double beta1;
        private final double beta2;
        private final double epsilon;

        private final long step;

        private final double[][][] parameters;
        private final double[][] vectors;

        private final double[][][] firstMoments;
        private final double[][][] secondMoments;

        private final double[][] vectorFirstMoments;
        private final double[][] vectorSecondMoments;

        private Snapshot(
                double weightDecay,
                double beta1,
                double beta2,
                double epsilon,
                long step,
                double[][][] parameters,
                double[][] vectors,
                double[][][] firstMoments,
                double[][][] secondMoments,
                double[][] vectorFirstMoments,
                double[][] vectorSecondMoments
        ) {
            this.weightDecay = weightDecay;
            this.beta1 = beta1;
            this.beta2 = beta2;
            this.epsilon = epsilon;

            this.step = step;

            this.parameters = copyOf(parameters);
            this.vectors = copyOf(vectors);

            this.firstMoments = copyOf(firstMoments);
            this.secondMoments = copyOf(secondMoments);

            this.vectorFirstMoments = copyOf(vectorFirstMoments);
            this.vectorSecondMoments = copyOf(vectorSecondMoments);
        }

        public double weightDecay() {
            return weightDecay;
        }

        public double beta1() {
            return beta1;
        }

        public double beta2() {
            return beta2;
        }

        public double epsilon() {
            return epsilon;
        }

        public long step() {
            return step;
        }

        public double[][][] parameters() {
            return copyOf(parameters);
        }

        public double[][] vectors() {
            return copyOf(vectors);
        }

        public double[][][] firstMoments() {
            return copyOf(firstMoments);
        }

        public double[][][] secondMoments() {
            return copyOf(secondMoments);
        }

        public double[][] vectorFirstMoments() {
            return copyOf(vectorFirstMoments);
        }

        public double[][] vectorSecondMoments() {
            return copyOf(vectorSecondMoments);
        }

        public static Snapshot fromSerialized(
                double weightDecay,
                double beta1,
                double beta2,
                double epsilon,
                long step,
                double[][][] parameters,
                double[][] vectors,
                double[][][] firstMoments,
                double[][][] secondMoments,
                double[][] vectorFirstMoments,
                double[][] vectorSecondMoments
        ) {
            if (weightDecay < 0.0 || !Double.isFinite(weightDecay)
                    || !(beta1 >= 0.0 && beta1 < 1.0)
                    || !(beta2 >= 0.0 && beta2 < 1.0)
                    || !(epsilon > 0.0) || !Double.isFinite(epsilon)
                    || step < 0) {
                throw new IllegalArgumentException("Invalid snapshot metadata");
            }

            Objects.requireNonNull(parameters);
            Objects.requireNonNull(vectors);
            Objects.requireNonNull(firstMoments);
            Objects.requireNonNull(secondMoments);
            Objects.requireNonNull(vectorFirstMoments);
            Objects.requireNonNull(vectorSecondMoments);

            requireSameShape(parameters, firstMoments);
            requireSameShape(parameters, secondMoments);
            requireSameShape(vectors, vectorFirstMoments);
            requireSameShape(vectors, vectorSecondMoments);

            validateFinite(parameters, vectors);
            validateFinite(firstMoments, vectorFirstMoments);
            validateFinite(secondMoments, vectorSecondMoments);

            return new Snapshot(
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

        private static void requireSameShape(
                double[][][] a,
                double[][][] b
        ) {
            if (a.length != b.length) {
                throw new IllegalArgumentException("Snapshot matrix group mismatch");
            }

            for (int g = 0; g < a.length; g++) {
                if (a[g].length != b[g].length) {
                    throw new IllegalArgumentException("Snapshot matrix row mismatch");
                }

                for (int i = 0; i < a[g].length; i++) {
                    if (a[g][i].length != b[g][i].length) {
                        throw new IllegalArgumentException("Snapshot matrix shape mismatch");
                    }
                }
            }
        }

        private static void requireSameShape(
                double[][] a,
                double[][] b
        ) {
            if (a.length != b.length) {
                throw new IllegalArgumentException("Snapshot vector group mismatch");
            }

            for (int i = 0; i < a.length; i++) {
                if (a[i].length != b[i].length) {
                    throw new IllegalArgumentException("Snapshot vector shape mismatch");
                }
            }
        }
    }


}
