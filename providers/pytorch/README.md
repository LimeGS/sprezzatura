# Retired Python provider

The Python adapter depended on the retired CLI. Use the C++ `sprezzatura-nn`
worker for streaming. It reads local checkpoints as data and checks their
identity. It does not implement the external batch provider protocol.
See the [native workflow](../../docs/tutorials/native-workflow.md).

## Streamed Qual V2 presence

This heading preserves historical links. The published checkpoint and command
are retired. The generic residual U-Net reader requires a separate `fibre_unet`
tensor group and an explicit `SPREZZATURA_NN_CHECKPOINT_SHA256` pin.
The synthetic [integration fixture](../../tests/integration/native_inference_chain.py)
checks the stream, tracing and field constraints. No production replacement
weights have been qualified. Historical reference probabilities and crossed-layer
acceptance remain separate obligations.

## Batch inference

`infer` and `infer-tiles` require an operator-supplied compatible local provider.
Neither the retired Python package nor a downloaded model is a fallback.
