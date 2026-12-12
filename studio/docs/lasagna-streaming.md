# Import a streaming Lasagna field

1. Open **Assets → Import assets**.
2. Choose **Lasagna URL · stream with vc_reader**.
3. Paste the field's `.lasagna.json` URL, not a TAR archive, bundle index or individual `nx`/`ny` URL.
4. Select the exact source CT acquisition and confirm that the Lasagna uses its native base grid. If the producer supplied a CT identity, Studio checks it rather than overriding it. Without that identity, your confirmation is recorded as **USER_CONFIRMED**, not as a producer guarantee.
5. Register the import and wait for it to complete. In **Start → Custom inputs**, choose **Lasagna surfaces** (or AFV + Lasagna), then select the imported asset.

The initial supported provider is the public `SharpMeow/lasagna-fields` Hugging Face bucket. General remote references remain disabled unless separately configured. No Hugging Face token or Gradio dependency is needed for these published fields; Studio never invokes `/make_field` or spends ZeroGPU time.

Assets are reusable components, whether imported inputs or generated results: **AFV files, Lasagna, Winding Fields, Meshes, Flattened sheets and Renders**. A receipt or bundle is a storage/provenance representation, not a scientific component category.

## PHerc0483A example

Source CT: **PHerc0483A · 20250521140913**.

```text
https://huggingface.co/buckets/SharpMeow/lasagna-fields/resolve/PHerc0483A/representations/predictions/lasagna/20250521140913-lasagna-de45f011/PHerc0483A.lasagna.json
```

Studio imports bounded metadata only, preserving the original manifest and inference receipt. Its managed execution manifest resolves relative channel URLs, binds the selected CT, and pins imported channel metadata. The existing CLI reader verifies those pins before reading chunks and rejects a silent portable-reader fallback.

All four channels are required: `nx`, `ny`, `cos`, and `grad_mag`. In this example `cos` has scaledown 1; the other channels have scaledown 2. These values describe the manifest's base frame; they are **not added to the CT input level**.

## Bounds and caching

- ROI controls and server preflight use declared crop-union coverage. Exactly adjacent boxes may merge; missing gaps never do. Validity-mask groups remain unsupported and are blocked.
- Streaming requires the CLI's pinned `ct` extra and streaming contract version 2 (protected requests and bounded decoding). Missing dependencies block preflight rather than falling back.
- Streaming channels must use raw uint8 or a validated Blosc configuration, without filters. Other codecs are rejected at import. Blosc headers must match the declared chunk before a fixed-size output buffer is decoded.
- Execution-time metadata, chunk transfers and cache revalidation enforce the HF URL/redirect policy, not just import-time requests. An authenticated loopback relay prevents the pinned native downloader from following unchecked upstream redirects; original HF URLs remain the cache and provenance identities.
- Channel/CT chunks use a server-owned shared cache, default **2 GiB**; explicit budgets below **0.25 GiB** are rejected because they would disable the native transport. Existing disk-reserve controls still apply.
- Metadata revisions and consumed encoded chunks retain hash-bound provenance. Studio recalculates imported payload hashes only on explicit revision reverification, not during coverage, planning or dispatch. Execution descriptors must still match their registered JSON, and the CLI retains its own channel-metadata/chunk validation. Re-import intentionally changed metadata as a new asset; ordinary Studio resolution does not certify unchanged payload bytes.
- Full scroll may still mean a very large computation. Streaming removes the up-front full download; it does not make prediction/solving free or establish scientific correctness.
