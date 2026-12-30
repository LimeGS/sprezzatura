# Shared terminology

Use the canonical term in new prose. Keep public spellings, filenames and protocol values unchanged.
Use *fibre* for the domain term. Preserve *fiber* in exact interface names and upstream quotations.
The last column identifies aliases, scope limits or related terms.
The linked interface controls the exact representation when formats differ.

## Volumes and geometry

| Term | Meaning and scope | Unit and domain | Related terms or distinctions |
| --- | --- | --- | --- |
| Computed tomography (CT) volume | Sampled density on a physical lattice | Scalar per voxel, dtype and scale from the [reader](ref/native-arrays.md) | A scan includes its calibration. A crop retains its coordinate frame. |
| Array index | Location in a dense scalar volume | Zero-based Z,Y,X within extents, X fastest in C order | A channel axis needs an explicit layout. Never infer it from extent two. |
| Physical position | Point in the calibrated scan frame | X,Y,Z in micrometres (µm) for the native workflow | Before you compare indexes with points, apply the [origin and spacing](guides/models/native-resample.md). |
| Spacing | Distance between adjacent samples along each physical axis | Positive finite XYZ values in µm | Pitch denotes the corresponding sampling interval. A voxel count has no length unit. |
| Winding field | Scalar phase on the field grid. Computed values outside observation support are not measurements. | Raw field units in the [workflow](tutorials/native-workflow.md), finite on support | Divide by positive `sheet_step` to obtain turns. One turn is a full revolution. A phase can exceed one. |
| Target gradient | Desired local change in the field | XYZ components in raw field units/µm in native recipes, turns/µm after normalization | An assembled [WFROWS1](ref/native.md) row already includes its coefficients. |
| Observation | Input used to constrain the field | Values, weights and units depend on the [generator](ref/native-observations.md) | A prediction becomes an observation only after conversion. |
| Support mask | Samples included in a product | Boolean membership, storage encoding per interface | Keep stored, observed and predicted validity distinct. A zero field value can be valid. |
| Anchor | Fixed node value that constrains the gauge | Finite values in the solver's field units | A positive gradient weight alone cannot fix a free additive offset. |
| AFV | [Fibre constraint archive](guides/field/native-afv.md) read by the AFV importer | Versioned SQLite input with source calibration | Preserve the identifier AFV. The Qual generator produces separate inputs. |
| Prediction | Frozen or live model output | Finite probabilities in [0, 1] for probability channels | Encoded features and phase have [separate domains](guides/models/native-prediction.md). |
| Isosurface | Geometry at a selected field level | Raw field level and physical vertices in µm in the native workflow | When `surface.turn` specifies turn geometry, set `surface.level` to an integer turn index. A mesh represents geometry. A chart assigns UV coordinates for flattening. |
| Sheet | Surface product for a selected level or turn | Geometry and validity in the chosen frame | A CT layer samples a signed offset along the surface normal. |
| TIFXYZ | [Surface exchange bundle](ref/native-render.md) with coordinate planes and validity | Per-pixel XYZ coordinates in output voxel units. Use the declared transform to obtain physical positions in µm. | Keep geometry masks separate from intensities. Check source transforms before reuse. |

## Execution and evidence

| Term | Meaning and scope | Unit and domain | Related terms or distinctions |
| --- | --- | --- | --- |
| Standalone workflow | C++20 [recipe runner](tutorials/native-workflow.md) and SDK | Local supported inputs and private workspaces | `sprezzatura` runs workflows. `sprezzatura-sdk` is the Python command. `sprezzatura-nn` serves native model streams. |
| Prepared solver | Native solver for assembled rows | `sprezzatura-native` or `sprezzatura wfrows` | The [Python pilot](ref/sdk.md) can launch it. The C binding has a separate lifetime. |
| Integrated CLI | Historical `winding-field` with its selected kernel | Archived scientific environment | The current distribution omits this Python CLI. |
| Studio | Integrated service and Web UI | Versioned parser and deployment contract | Use “Web UI” for the browser interface. Keep Studio in service and source names. |
| MCP | Model Context Protocol | Operations supported by the selected server | The [local server](ref/native-mcp.md) and Studio expose distinct tools and access controls. |
| PCG | Preconditioned conjugate gradient iteration | Count completed iterations | A Schwarz sweep visits the ordered blocks. A sweep and an iteration have different costs. |
| AMG | Algebraic multigrid preconditioning | Profile-specific grid and memory limits | [CPU preconditioners](explanation/field-preconditioners.md) define applicability. |
| Residual | Equation defect for the current iterate | Norm, reference scale and tolerance per solver | Distinguish the recurrence from a fresh evaluation. The [certificate](explanation/certificate.md) addresses a separate error bound. |
| LSCM | Least squares conformal map | UV chart initialization or selected flattening | [SLIM](guides/surfaces/native-slim-cpu.md) denotes scalable locally injective mappings. Examine the effective backend. |
| Checkpoint | Durable state for a compatible continuation | Versioned state, cursor and identity per [profile](explanation/recovery.md) | A generation is a particular committed state. A snapshot need not be resumable. |
| Receipt | Recorded operation, identities and reported result | Per-product schema | A digest detects a byte difference against a trusted value. Authenticate the producer separately. |
| Campaign | Coordinated [qualification](migration/qualification.md) run | One invocation and its isolated evidence directory | A plan enumerates work. A pilot tests a subset. Neither grants release qualification. |
| Verification | Decision on an acceptance criterion | One requirement, check, snapshot and environment | A trace links evidence. A missing record leaves the check unverified. |

## Technical words in context

Use these terms for the specified objects and operations.
The categories refer to rules 1.5 and 1.12 in the [writing guide](engineering/writing.md#review-all-53-rules).
A technical use does not authorize other meanings of the same word.

| Term | Category | Meaning in this project |
| --- | --- | --- |
| Mesh | Scientific noun, 7 | Vertices and faces that represent a surface |
| Mask | Scientific noun, 7 | Array that identifies the samples that meet a specified condition |
| Scan | Scientific noun, 7 | CT acquisition or the resulting volume. Name the volume explicitly if a distinction is necessary. |
| Sweep | Scientific noun, 7 | One scheduled pass over the blocks of a solver |
| Stage | Computer science noun, 19 | A named part of a workflow with specified inputs and results |
| File | Computer science noun, 19 | Data at a named path in a filesystem |
| Run | Computer science noun, 19 | One execution of a workflow with its own state |
| Recipe | Computer science noun, 19 | Document that specifies the inputs and settings for an operation |
| Option | Computer science noun, 19 | Named control for a command or operation |
| Parameter | Computer science noun, 19 | Input that controls the operation of a command or algorithm |
| Default | Computer science noun, 19 | Value or behavior that applies in the absence of an explicit setting |
| Flag | Computer science noun, 19 | Named option on the command line. A switch takes no value. Other options require a value. |
| Path | Computer science noun, 19 | Location of a file or directory in a filesystem |
| Array | Computer science noun, 19 | Ordered values with one or more dimensions |
| Descriptor | Computer science noun, 19 | Object with the location and properties of an input |
| Environment variable | Computer science noun, 19 | Named string that a process can read from its environment |
| Guard | Computer science noun, 19 | Test that limits an operation or marks samples in a mask. The selected route determines the effect. |
| Run a command | System operation, 2c | Start the specified program with the given arguments |
| Select a file | User interface operation, 2b | Choose a file in the application |
| Solve a system | Mathematical operation, 3a | Compute a solution for the specified equations and stopping criteria |

## Writing about results

| Preferred term | Use it for | Avoid this ambiguity |
| --- | --- | --- |
| Candidate sheet | An extracted surface under investigation | A completed mesh can cross physical sheets. |
| Physical sheet | Material followed through the original CT | A constant field level alone does not identify it. |
| Physical review | [Inspection against the original scan](pipeline/review.md) | `physical_review: "unassessed"` leaves the question open. |
| Voxel | One volume sample | A pixel belongs to an image. A coordinate needs an explicit frame. |
| Geometry mask | Valid surface mapping | An individual CT layer has a separate sampling mask. |
| Turn | One revolution around the scroll axis | A level is a scalar value. Spiral extraction uses a calibrated convention. |
| Convergence | Satisfaction of a stated numerical stopping criterion | File integrity and physical accuracy require separate evidence. |
