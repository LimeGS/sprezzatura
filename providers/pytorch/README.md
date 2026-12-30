# Retired Python provider

The Python adapter depended on the retired CLI. Use the C++ `sprezzatura-nn`
worker for streaming. It reads local checkpoints as data and checks their
identity. It does not implement the external batch provider protocol.
See the [native workflow](../../docs/tutorials/native-workflow.md).

## Streamed Qual V2 presence

The [streaming worker](../../docs/guides/field/native-networks.md#qual-v2) accepts the pinned Qual V2 `network_weights` group.
The generic residual U-Net uses `fibre_unet`. Do not combine the groups.
Set `SPREZZATURA_NN_CHECKPOINT_SHA256` to the trusted checkpoint digest.
The synthetic [integration fixture](../../engine/tests/native_inference_chain.cpp)
checks the stream, tracing and field constraints. No production replacement
weights have been qualified. Historical reference probabilities and crossed-layer
acceptance remain separate obligations.

## Batch inference

`infer` and `infer-tiles` require an operator-supplied compatible local provider.
Neither the retired Python package nor a downloaded model is a fallback.
