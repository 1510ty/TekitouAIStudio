package com.mc1510ty.TekitouAIStudio.transformer.training.encoding;

import java.util.Objects;

public record EncodedSequence(
        int[] tokenIds,
        boolean[] lossMask
) {

    public EncodedSequence {

        Objects.requireNonNull(tokenIds, "tokenIds");
        Objects.requireNonNull(lossMask, "lossMask");

        if (tokenIds.length != lossMask.length) {
            throw new IllegalArgumentException(
                    "tokenIds and lossMask must have the same length"
            );
        }

        tokenIds = tokenIds.clone();
        lossMask = lossMask.clone();
    }

    @Override
    public int[] tokenIds() {
        return tokenIds.clone();
    }

    @Override
    public boolean[] lossMask() {
        return lossMask.clone();
    }

    public int length() {
        return tokenIds.length;
    }
}