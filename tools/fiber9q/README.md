# Fiber9Q

Use the [9 µm training and precision guide](../../docs/guides/field/fiber9-precision.md)
for the build, input contract, experiment design, measured results and limitations.
This directory is an offline experiment. The native worker has no Python dependency.

From the checkout root with the CPU build, the optional requirements
and a prepared Fiber9 R2 manifest, run the following commands.

```bash
export PYTHONPATH="$PWD/tools/fiber9q:$PWD/tools/repo"
export SPREZZATURA_NN_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tools/fiber9q/tests
python -m fiber9q.study ../data9/manifest.json ../f9-smoke
```

| Module | Purpose |
| --- | --- |
| `fiber9q.tracing.diagnostic` | [Calibrate 21 candidates on S5 and compare their maps and traces with Qual V2 on S1A](../../docs/guides/field/fiber9-precision.md#ensemble-diagnostic-before-b4) |
| `fiber9q.tracing.map_study` | [Compare B3-6000, B3-10000, V2-6000 and Qual V2 maps and traces at five temperatures on eight S1A cubes](../../docs/guides/field/fiber9-precision.md#matched-maps-and-traces-for-b3-v2-and-qual-v2) |
| `fiber9q.b3.colab` | [Train B3 from scratch and select on S1A by native tracing at 264³](../../docs/guides/field/fiber9-precision.md#b3-training-and-native-selection) |
| `fiber9q.tracing.refinement` | [Compare V2-6000 traces, presence maps and physical batches](../../docs/guides/field/fiber9-precision.md#refining-v2-traces-and-comparing-presence-maps) |
| `fiber9q.tracing.ablation` | [Evaluate auxiliary predictions and wide inference windows](../../docs/guides/field/fiber9-precision.md#auxiliary-predictions-and-wide-windows) |
| `fiber9q.tracing.contexts` | [Compare V2 at four inference sizes and Qual V2 at two sizes](../../docs/guides/field/fiber9-precision.md#comparing-inference-context-sizes) |
| `fiber9q.tracing.run`, `native/trace_main.cpp` | [Trace full S1A cubes with V1, V2 and Qual V2](../../docs/guides/field/fiber9-precision.md#paired-whole-cube-tracing-at-9-µm) |
| `fiber9q.v2_colab`, `fiber9q.v2`, `fiber9q.v2_data`, `fiber9q.v2_loss`, `fiber9q.v2_eval` | [Train V2 on 96³ pairs and compare on the fixed 64³ validation views](../../docs/guides/field/fiber9-precision.md#v2-bf16-training-on-a-blackwell-gpu) |
| `fiber9.prepare`, `fiber9q.data` | Check the original human annotations, resample CT, partition source boxes, prepare offsets and edges |
| `fiber9q.model`, `fiber9q.quant`, `fiber9q.losses` | Build the graph, simulate packed products and supervise the heads |
| `fiber9q.run`, `fiber9q.train` | Train one model, fork or resume with verified state |
| `fiber9q.study`, `fiber9q.bench`, `fiber9q.search` | Compare A–G and schedule controls, record isolated and joint sensitivity |
| `fiber9q.export`, `fiber9q.report` | Produce a native bundle or regenerate the comparison table |
| `fiber9q.geometry`, `fiber9q.final`, `fiber9q.downstream` | Evaluate windows and matched products, guard the final holdout |

The modified code derived from the AFV training project is under
[`fiber9`](fiber9/NOTICE). Keep its [Apache license](fiber9/LICENSE).
Obtain the input data separately under the [dataset terms](https://dl.ash2txt.org/LICENSE.txt).
