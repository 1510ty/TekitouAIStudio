package com.mc1510ty.TekitouAIStudio.model;

public enum LayerType {

    SCALAR_LSTM(1, "Scalar LSTM"),
    MATRIX_LSTM(2, "Matrix LSTM"),
    TRANSFORMER(3, "Transformer");

    private final int id;
    private final String displayName;

    LayerType(int id, String displayName) {
        this.id = id;
        this.displayName = displayName;
    }

    public int getId() {
        return id;
    }

    public String getDisplayName() {
        return displayName;
    }

    public static LayerType fromId(int id) {
        for (LayerType type : values()) {
            if (type.id == id) {
                return type;
            }
        }

        throw new IllegalArgumentException(
                "Unknown layer type: " + id
        );
    }
}