# Follow-up experiments, 2026-12-21

Sibling directories under the same private experiments root:

- `sprezzatura-rank.FdGcbb6W`: dense synthetic sampling, rank, solve,
  paired noise and subset certificates. Read `replay.md`. Final
  manifest `7acc06e9bbb0ab14527d1f990ea386d84a456fe9af515f0517d06027ae409b30`.
- `sprezzatura-parents.d21KiVQG`: paired source identities and CT window
  inventory. Read `windows.md`. Window manifest
  `2e06502211a034923cc3a0933d1316fa6e7e10f0183f571aed47d9f735241671`.
- `sprezzatura-ct.9F0HKPyO`: the 300 CT blocks for the local contrast
  diagnostic are already verified. Read `protocol.md` and `replay.md`.
  Final manifest `4787b9a1346ec8f514156b48262ccf0e95617806ea1db6b5fa0270afb879e1d7`.
  The synthetic regression command is `node negative.mjs ABSOLUTE_BINARY`.
  The paired points, keys and blocks stay private. No repeat download.

These exploratory CT samples cannot serve as blind acceptance points.
`sprezzatura-veto.vwdYJZ45` contains six exploratory Paris4 fits and
the saved coefficients. Read `protocol.md`, `replay.md`, `summary.txt`,
`training-0.txt` and `training-1.txt`. Main manifest `SHA256-FINAL`:
`449c4755ed22642fb3bd864fa9b790735c4ecdfcbd15c374a2fd4af8880d50ae`.
Supplement `SHA256-REVIEW`:
`f96144e90502dcc2731a76918cc0da4218f05eb42cfc020f9c21c9798a8123c6`.
Static reporting review closed after checking all 1,296 sector flags
and the separate review record. It supports the engineering veto only.
Use the revised path decisions. No configuration passed. Maintain NO-GO
for engineering. Preserve all nine fragments, their crossing exclusions
and both conversions. Never tune on them or treat them as blind paths.
Use training data or synthetic controls for subsequent diagnosis. The
larger training sample contained only two fragments reaching one net
turn per conversion. Neither met the joint endpoint and range check.
Registration and a blind test of physical continuity remain pending.

`sprezzatura-cause.nGaCjbzR` contains the subsequent training-only
postmortem, manifest `4a6be4796d16d5feaad4cf05c87db7d5d26556a82f7e4ea0b305c74e40b2e9ba`.
See `summary.txt`, `force.txt`, `review.md` and `replay.md`. Use
`compiled.sha256`, `tracked.sha256` and `family.sha256`. Both V terms
separately broke first returns with all H present. Other H already
damaged the interior of one training arc. Keep the nine withheld
parents excluded and never retune from the veto.

`sprezzatura-returns.voLJpXR6` tested three exact returns per training
arc. Manifest `2f1348eefc4c1b436894ce36190ccc5712ce53d1dfee43f61a66ae7a934d468b`.
Both fits exited 2: all six additional contrasts per conversion failed.
See `protocol.md`, `replay.md`, `0.txt`, `1.txt`, `0.check` and `1.check`.

`sprezzatura-distributed.8mL2eCtb` retained the six equalities and
multiplied full-turn H vertex consensus weights by 10000. Manifest
`8ef27ad55c29ad7cb1bcf7dffe4a94eb1266bdcd4b5e938894272cc885274241`.
REJECT: long arc ranges below 0.015 but 3–5 nonpositive steps per arc
and 106/107 newly failing other fragments versus 17 recoveries in each
conversion. See `protocol.md`, `replay.md`, `0.compare`, `1.compare`.

`sprezzatura-shared.TEW04ukV` tested a single joint correction of
violating extreme pairs and nonpositive steps. Manifest
`df9391bcfd758739ffceaf003f7af2db86a9ab92e5d93d5f82c1444175fdf64c`.
REJECT: 352/357 fragments still failed elsewhere and 790/787 newly
failed. See `protocol.md`, `replay.md`, `0.local` and `1.local`.

`sprezzatura-qual-span.vBjbG6cs` screened the separate Qual DLS archive
in native Z [6508,7750). Manifest
`67b436fd7b77ec16634e08fb4b7a62d692758bec0eefce8781c0b54582bcf8d3`.
At r=2 mm and S=0.25, zero strict H parents survived; ten survived
only in the diagnostic retaining long edges. No DLS axis verified.
See `protocol.md`, `replay.md`, `result.txt` and `checks.txt`.

`sprezzatura-qual-angle.aDSakvtY` checked angular order on the ten
diagnostic Qual DLS runs. Manifest
`612657587924dd61dffe723d3955a00ec00c4a25a9f725bfe396b28454d5b64f`.
Four excluded under the same hypotheses, four fixed-center geometric
witnesses and two unresolved. No common axis or physical support
established. See `protocol.md`, `result.txt`, `replay.md` and `reset.txt`.

`sprezzatura-qual-common.JMxpduis` intersected the four fixed-center
witness sets. Manifest
`67d5d7d6729074afc7482cc8a568e0e6890eeb12caf81d2b6ad2108a8721f498`.
No common constant center on the quarter-mm grid. The necessary
varying-axis test retained 74 rounded positions. See `common.txt`,
`protocol.md`, `regression.txt` and `replay.md`. Feasibility unresolved.

`sprezzatura-qual-tilt.tliwqbaL` found 25 shared tilted axes with
three net turns on all four Qual diagnostic polylines. None passed
strict joint monotonicity. Off-grid feasibility remains unresolved.
Manifest `b311f1914686304e3ffba4398debec776dfcba758efb30b0c44367972cdbd6b7`.
Use `measured.sha256`, `protocol.md`, `tilt.txt` and `replay.md`.

`sprezzatura-qual-box.HAjZN7ci` bounded joint monotonicity between
affine-axis samples. ABSTAIN at 200000 visits, 106 unvisited boxes,
no joint witness. Manifest
`3521b0c91b8c4b5cb586b30b4d84e55045ddbf66b9179272346db6ceb42f29fc`.
See `amendment.md`, `measured.sha256`, `box.txt` and `verify.txt`.

`sprezzatura-qual-resume.C13aBmAZ` tightened vertex radius bounds.
Manifest `816ec9e6e391d6ed10fac1b2a4e57c582f35deec080531262d48e4d58da0ae75`.
ABSTAIN after 1000000 visits. Keep all five depth lists (550266
unresolved) and pending.5 (90 unvisited). Do not use the Q1 external
restart argument. See `plan.md`, `replay.md`, `verify.txt`, `history.txt`.

`sprezzatura-qual-loss.ALdiJlSy` measured minimum angular drawdown
on the 25 common tilted axes. Only run 5 had positive minima. All
selected peaks and troughs mapped to the same 88.54 µm stored edge.
Manifest `558766f6e168452dd33be3db2a5f40ca4a909525ead2a20515e58963f475bdd4`.
See `plan.md`, `verify.txt`, `location.txt` and `replay.md`.

`sprezzatura-qual-rdp.eUNMiTKI` tested omitted vertices with retained
endpoints fixed. The selected reversal persists on 25/25 axes under
the assumed segment bound. Manifest
`f5244a7465b2036e0d6bc313599404bf2a5ca338e84f23ea84e7a6abd8b21c1e`.
See `plan.md`, `verify.txt`, `projection.txt` and `replay.md`.

`sprezzatura-bounds.vUec9NF4` ran cyclic projections with retained
range inequalities on the two Bruniss training conversions. REJECT:
1890/1944 ranges failed and 219/205 steps were nonpositive.
Manifest `c0475e239c0d2713ca438097f52f421ab927bb0988356e07d80823ad3e6c1cd9`.
See `protocol.md`, `verify.txt`, `replay.md` and both `.rounds` logs.

`sprezzatura-cert.XShFQO3J` tested local incompatibility of training
return contrasts. All 12 abstained: five numerical rank screens and
seven negative trial margins. Feasibility remains unresolved.
Manifest `82792237fb1c1a28a264d40e228a223df5616c5fc8cc59d915939c028e2c3b8d`.
See `protocol.md`, `replay.md`, `0.txt`, `1.txt` and both `.audit` files.

`sprezzatura-lp.q5DimpEo` stacked the six windows in each mode.
Primal candidates failed. Exact dual certificates rule out the
0.10-turn range on this 1 mm grid: bounds 0.168018751/0.167137623.
Manifest `e083f919991ed8c3e16b5c59dd0091861ec2f8d0739ec5b9085c9b5553231b58`.
See `protocol.md`, `dual.md`, `replay.md`, `*.integer` and `*.recheck`.

`sprezzatura-fine.plBwihLo` verified the same selected pairs at seven
isotropic spacings in both modes. All 14 admitted witnesses; all
pair-only fields failed orientation. The full training vertex support
screen found no missing coefficients on the 512 steps in either mode
only at 307.2 and 614.4 µm. Full fits and identification remain open.
Manifest `dae092f9f140a75ce5466b43185046ee7c391d405e48106a28ad98133355f7ce`.
See `protocol.md`, `ladder.md`, `support.md`, `*.log` and `*.support`.

`sprezzatura-full307.8qYncqdc` tested all divisor-8 training fragments
on the 307.2 µm grid. REJECT: 305/303 range failures and 286/211
nonpositive steps. Use `corrected.cpp` for zero progress. See
`protocol.md`, `verify.txt`, `*.recheck`, `regression.txt`, `replay.md`.
Manifest `0c5c0216d0ba85949e8ebb26862160e41fe7e2fa5e1076b2542f73c83f47bb49`.

`sprezzatura-steps.GYFilgY8` jointly imposed equal first-turn steps.
REJECT: 301/297 range failures, 0/512 nonpositive steps in both modes
but 188/181 nonpositive half steps out of 1024. Use `strict.mjs`,
`interior.md`, `*.middle`, `verify.txt` and `replay.md`.
Manifest `9983c02f94d35d66a20a3ff3a9b180003327b5ce018a8c7e22ce0ddee745413b`.

`sprezzatura-slope.832q2fiM` added first-turn edge inequalities.
REJECT: 680/646 nonpositive edges, 25/22 nonpositive half steps,
314/315 range failures. See `protocol.md`, `verify.txt`, `*.before`,
`*.middle`, `replay.md`. Manifest
`fd7f69e988ab73fe4fc196353cf813bee04d437233514508c5a73461461a8a62`.

`sprezzatura-flips.2cpjJ7Z8` reproduced both slope fields exactly.
Last losses: later edges 317/320, ranges 16/21, equalities 347/305.
No shared strict majority. See `diagnostic.md`, `verify.txt`, `replay.md`.
Manifest `42e5ac526d9342241ccfaa242119171d0954e6bdf970298fd4cdd682fa1d992c`.

`sprezzatura-null.Uk77fgV6` preserved equalities in correction directions.
REJECT: 199/209 nonpositive edges, 5/2 nonpositive half steps, 311/310
range violations. Worst V range increased to 0.3075/0.3926 turns.
See `protocol.md`, `verify.txt`, `crossing.cpp`, `replay.md`.
Manifest `773607b9901a95a0afd5b9cfe2791c4e214c1276278e25fc45cc186dac3da73c`.

`sprezzatura-local.yzFDBvIs` compared V excess in slope and null.
Shared extrema contrasts accounted for 22.29%/28.05% of increases;
neither worst contrast shared support. See `protocol.md`, `verify.txt`,
`replay.md`. Use `measured.sha256` for the compiled sources.
Manifest `5c5c97f57790ebcf211864e80ffdf34a5c2f3d851ad53604e41decd434e93f89`.

`sprezzatura-bridge.XW5QlX3i` replayed sweep 1024 of null exactly.
Range cuts touching both supports accounted for 1.20%/76.96% of gross
increases. No shared majority. See `diagnostic.md`, `*.trace`, `verify.txt`
and `replay.md`. Manifest
`628d469d5becbb8c10c61ba6c83d7609d4c4e108cef34a442247e8c01ae7a314`.

`sprezzatura-onset.lmG5aegT` replayed all 1024 sweeps. First excess
in both fixed V contrasts: sweep 33, new cut 48, other H. Last entry:
195/994, linked H/other H. See `onset.md`, `*.events`, `*.history`,
`verify.txt`, `replay.md`. Manifest
`7f43b07dfd521882b240f5909a56b23e41c94a178572605bd447b7631a837d7b`.

`sprezzatura-origin.kfiMB6x4` verified identical H parent and ordered
pair, same V parent with different pairs. Only the first raw copy
stayed within the V limit. Both violated equalities. See `origin.md`,
`identity.txt`, `*.effect`, `verify.txt`, `replay.md`. Manifest
`05e4da53f4c0647a0c2117bebd63fdd0d900d2ee9b2ceb0950ba2b09ddab4e10`.

`sprezzatura-joint.6fLq09yp` and `sprezzatura-jointcheck.c8wXBb2W`:
local range witness for both selected fragments with 516 equalities.
Transfer: 7/6 new fragment failures, 538/625 new nonpositive edges,
229/304 recovered edges. See `joint.md`, `*.joint`, `*.transfer`,
`verify.txt` and `replay.md`. Initial and supplemental manifests:
`931db61096e5d8cc6d7ad6b331921ade50403d805ae4d7f3747e12217c7b1506`,
`727a72cf4f4dff1460491b0b781c45a435107151f59b6e83cb7b5557f766e02e`.

`sprezzatura-guard.KajNQjih` protected all 9292/9268 positive edges
in the local branch. Both ranges passed; zero new nonpositive edges,
159/173 recovered, 657/667 remain. Five new range failures per mode.
See `joint.md`, `*.joint`, `*.transfer`, `verify.txt`, `replay.md`.
Manifest `41e40836eb7bd17752957d95d48dc24624b68037dae897a8d4d7d31d692ae7f8`.

`sprezzatura-keep.558rupbQ` preserved passing ranges and positive
edges at the local final scan. No new failures. Other failing ranges
worsened on 31/32 fragments, by up to 0.507663/0.518731 turns.
See `keep.md`, `*.joint`, `*.kept`, `*.transfer`, `verify.txt`, `replay.md`.
Manifest `f72c354f0ecec07198805cdb41141979f33652ce36954906e40feb70f8312dd1`.

`sprezzatura-cap.g32zJN3f` diagnostic only. Mixed precision can
activate unchanged fragments. The initial runs activated 245/256 H
and 44/45 V fragments. Use capcheck for the corrected comparison.
Manifest `9a43125b56e5a9e826fd90e309f5ef7dbd9d56848f751ba5eda0a2d07c158eb3`.

`sprezzatura-capcheck.nqj0qdmO` used extended activation and checked
13449/13441 paired ranges. No prior failing range grew; no new
failures. Remaining range failures 489/491, nonpositive edges 632/653.
See `cap.md`, `paired.txt`, `verify.txt`, `replay.md`, `pairs.sha256`.
Manifest `e3b4f3cd2ad1fc91d8dd66abc6261d6efc01fdc53f4934593b1f357cc86118aa`.

`sprezzatura-contract.1O8CXu9y` retained 90% of each excess above
0.10 around H-only sweep 33. Both modes passed all previous checks.
No prior failure missed contraction or grew; 0 new failures. Range
failures 490/492 -> 484/488; edges 816/840 -> 614/647. See
`contract.md`, `paired.txt`, `verify.txt`, `replay.md`, `pairs.sha256`.
Manifest `de68a150c53eef87e18a8d86f0eefcba0da41c8c301d71d85a96a5e5a7539ba8`.
Closing independent review pending (reviewer usage limit).

`sprezzatura-allrange.F4Rz0VFg` applied absolute 0.10 cap to all
fragments at sweep-33 H-only baseline for 1024 sweeps. Negative within
budget: remaining other range failures 1/7 (1 new failure in mode 1),
new nonpositive edges 3/14, remaining edges 607/619. Paired decimal
check includes maxFinal per family. See `allrange.md`, `paired.txt`,
`verify.txt`, `replay.md`. Manifest
`fb5fdf18b60fe536fe7898df3fc38510b84747e834f2d2dcbb954e658efc6f3a`.
Final review pending at handoff.
Allrange static review closed PASS. Remaining range failures 1/7
and new edges 3/14 confirm negative within 1024 sweeps.

`sprezzatura-converge.k2IxVi2f` repeats allrange with 4096 local
sweeps. Initial 420 s watchdog replaced by 3600 s; first two
attempts stopped before producing a field. See `converge.md`,
`replay.md`, `run.sh`. Execution pending.

`sprezzatura-converge.k2IxVi2f` with 4096 sweeps removed every other
range failure in both modes (max final widths <=0.09999999); all
equalities and targets passed. Mode0 also had 0 new nonpositive edges
(212 recovered, 604 remaining); mode1 had 7 new nonpositive edges
(235 recovered, 612 remaining). Mode0 witness true, mode1 false;
combined INCONCLUSIVE. Watchdog raised 420s->3600s. Manifest
`3f38e4b33ee2c15d2e334eaf636ece9e061f6f9bf1e817c145d26fd047cd81f2`.
Converge static review closed PASS; mode0 witness and mode1 edge-sign
failure confirmed.

`sprezzatura-converge8k.WXMoJYya` repeats absolute range test with
8192 local sweeps, same constraints, watchdog 3600 s. Execution
started; results pending.
Converge8k binary.sha256 corrected from absolute temporary path to
relative bridge; clean rebuild matched hash 33f387bc... and review
closed the finding. Results pending.

`sprezzatura-converge8k.WXMoJYya` with 8192 sweeps: all ranges pass in
both modes, equalities and targets pass. New nonpositive edges 0/1
(recovered 212/236; remaining 604/605), down from 0/7 at 4096 and
3/14 at 1024. Combined INCONCLUSIVE. Manifest
`0c94a1071271a6d7a420e0fe1dfa05d5efa87ead5559adfdee3268cd30717e08`.
Converge8k review closed static; newEdges 1 at mode1 remains.

`sprezzatura-converge16k.W4QQNZ5r` repeats with 16384 local sweeps;
controls PASS, watchdog 3600 s, review requested. Execution pending.

`sprezzatura-converge16k.W4QQNZ5r` with 16384 sweeps: local WITNESS
in both modes. All ranges <=0.10, 516 equalities, targets pass; new
nonpositive edges 0/0 (recovered 212/236; 604 remaining each).
maxFinal H/V <=0.09999999. Disposable local branch only; original
field unchanged. Manifest
`392c80c99d42712d4987a21079e8390eb41980bd3be8da033f4cff9f159a977e`.

`sprezzatura-polish.k10CUCIH`: final-field polish after original replay,
16384 sweeps, step+positive-edge guards, dynamic ranges. Static review
PASS after fixes (watchdog 7200s, binary/extended check, field hash
size check, baseline checks). Execution pending.

`sprezzatura-polish.k10CUCIH`: final field after original replay
polished 16384 sweeps. Range failures 0/0, max <=0.09999999, step
violations 0/0, edges new 0/0 (recovered 33/32; remaining 166/177),
within 0/2 both. final_field_constraints=WITNESS but arc score fails.
Field SHA f5ee6e.../c00a31.... Manifest
`3b3325fc1adefb21cd2e52f857022e862c6ecbd54121fb5910f2c58d8507fc2d`.
Polish static review closed PASS; replay base edge note fixed
199/209 and manifest updated to
`42b9ad88847bf585236549ba6d1130de77546a53290e89936ad3626e202a67ed`.

`sprezzatura-drift.HkgzmrEv`: adds linear local drift cuts at 1/2/4mm
on both arcs to final-field polish; requires med<=0.02/p95<=0.05 and
within=2. Controls PASS, static review requested, execution pending.
Drift static control review: code fixes verified; binary.sha256
observed synchronized after recompile (8903627c... equals tmp bridge
and both private/evidence). Pending scientific results.

`sprezzatura-drift.HkgzmrEv`: final field with 1/2/4mm drift cuts
reaches within=2/2 both modes, med max 0.000623/0.000592, p95 max
0.037918/0.038999, range fail 0, steps 0, new edges 0, recovered
42/30, remaining nonpositive 157/179. Field SHA 67127ca.../15d43a....
Training witness only. Manifest
`75233ca5cfbb90801e562a6997c6583509fd0515650d990c26634a02cc7f5944`.

`sprezzatura-alledges.cx9IY2NH`: all 10108 edges guarded; requires
remaining/below-target edges 0 plus prior constraints and within=2.
Controls PASS, static review requested, execution pending.

Alledges precision review: added inner 1e-9 margin, extended marginOver
with binary agreement and synthetic boundary controls, and 10108-row
edgerows decimal oracle. Controls PASS; execution restarted.

`sprezzatura-alledges.cx9IY2NH`: all 10108 edges guarded; negative
within 16384 sweeps. Range failures 5+12/3+10, max final V ~0.1029,
newEdges 24/25, remaining 88/83, belowTarget176/170, within1/1.
Edgerows 10108 verified. Manifest
`bab782758ad0f7781b8f0b5755cc8b6a118f5565534a9b7210a48d2de383f7a3`.
Alledges review closed PASS after manifest sync; SHA-FINAL updated to
`a51c67257ddf47a4764f65cf808f6dd02630cd56b476f888c3187c2892528a3f`.

`sprezzatura-alledges32k.hGCGIaT2`: duplicate polish budget 32768 sweeps
with all edges/derive/range criteria; controls PASS, static review
requested, execution pending.

`sprezzatura-alledges32k.hGCGIaT2`: 32768 sweep all-edges attempt
negative. Range failures mode0 4+11 / mode1 3+11; newEdges18/23,
remaining73/74, belowTarget145/148, within1/1. Manifest
`1edd19c3243ba5ec56bf139e4d935af5c3cbaa6485c74b29a51d9796ebc14a14`.
Alledges32k static review PASS closed.

`sprezzatura-edgerange.ei7oT1i3`: diagnostic all edges+ranges without
drift cuts at 16384 sweeps. Controls PASS, static review requested,
execution pending.

`sprezzatura-edgerange.ei7oT1i3`: without drift cuts, ranges 5+12/4+11,
new edges25/24 remaining89/84, within0/0. Localizes conflict to
range↔all-edges independent of drift. Manifest
`6b0a7db102da0ff6e847f2177ec727702a3efcbd34934c3d263c3ab8779a3e41`.

`sprezzatura-warm.ESGLQW9m`: two-phase warm start positive guards
first 16384, all edges next 16384; controls PASS, review requested,
execution pending.

`sprezzatura-warm.ESGLQW9m`: two-phase warm start negative. Mode0
range 5+14 maxV .10260 newEdges25 rem88 below169 within1; mode1
range5+13 maxV .10229 newEdges25 rem82 below165 within1. Manifest
`52d8c987320140d2525eeddba097bee093e4fbcd032f1f27b7003082b73c365a`.
Warm two-phase static review PASS closed; INCONCLUSIVE negative.
Warm two-phase static review PASS closed; INCONCLUSIVE negative.

`sprezzatura-heldval.pbwpHaJn`: frozen drift witness evaluated on
held.bin 9 traces/mode: all 9 ABSTAIN because unsupported samples
640-750/769 (coeffs unseen by train); held_passed 0/0. Manifest
`72d0753939774113c5cbf8125affc16b7d238a57eb8116cfc7ec1ae04636c33e`.
Heldval static review PASS closed; manifest updated to
`109b348ae0971b3189c2e79242c2be55828ec6b14c871dc3f7a24be936939d57`.

`sprezzatura-supportscan.NUJitZwk`: divisors 8/4/2/1 of train.bin
identical (13451/13443 rows; vertices 4286853/4286857); held
unsupported 6542/6530 of 6921. Manifest
`e49b0917ed74d0e9c2efab8d09c68bc71e0144569808756a3ea2fa18e81dfd27`.
Supportscan static review PASS; headers/inputs added; manifest
`a4df3580714f5136f973f984c7da2d2167a729c2693bd3168ffc46dea482c51a`.

`sprezzatura-dense.P1Jp4Q6j`: export dense training set from local
AFV removing mix&7 subsample while preserving hold/mask exclusions.
split.cpp modified line 98; compiled; export running.

`sprezzatura-dense.P1Jp4Q6j`: full local non-overlap training export
106522 parents, 106871/106856 rows, seen_coeffs 584522/584504,
unsupported 2817/2785 of 6921; still 0/9 held traces fully supported.
Manifest `61d7356f74c144ba32356be32e91b7dbf8edcd19fe29e350285bd92bd0842862`.
Dense export static review PASS closed.
Dense support runs: longest 33-294 samples; only trace2 reaches 294>256;
frozen field still abstains; manifest now
`3104e8d1fde8c5cf10a646aa34744debb2cf0b21ccc44a4b1c1f51c308792742`.

`sprezzatura-coarse.gpJarVX0`: 614.4um grid dense held support 0/6921
unsupported both modes; frozen 2134/2162; short rows 106835/106820
alone cover 80290/80263 coeffs with 0 unsupported. Manifest
`7f5a07dc589139f090a316177442079403cc01a8ebe154037c798b25c8a5c62b`.
Coarse pack completed with headers, inputs hashes, replay notes;
manifest `8af600c9d02ac0c568cf04fdc2950d69d572f5c9aa509a381e1a050c67064aec`.
Coarse pack static review PASS closed.

Coarse cover subset: 4800 parent records, rows 4812/4814, vertices
3480024/3480801, 2 arcs, seen 80290/80263, unsupported 0/0. Manifest
`ac814bfad274f7e81fa016afd9cedc0537f3fe81ae76a8ebec6648afa1c0f17e`.
Cover traceability completed: filter_out ids=4800, cover_short
long_arcs 2/2, filter range check; manifest
`5880db8a41bd08eb9d12a2057762d08bd7e64b8e9c6f90a1f5389319a23737ba`.
Cover traceability static review PASS closed.

`sprezzatura-coarsefit.jEV1ghpJ`: coarse grid 17x131x131, divisor1,
train_cover symlink; compilado bounds drift (polish+local). Pendiente
ejecución y evaluación held.

`sprezzatura-coarsefit.jEV1ghpJ`: first coarse-grid cover fit negative
within 16384 polish sweeps: ranges 120+840/116+849, max 1.57,
newEdges442/518, within0/0; final eq <=7.8e-16. Manifest
`9792bb5235e94ec77791b2f784ad85ba2351fb606fc55a31d1bc0387063a6892`.
Coarse grid no-edge-guards negative: ranges 116+876/117+902,
max1.63, within0. Manifest
`16f2b521dc7cb1a03de29c2a17877ce975a66de93a694b2c1754e24567ab23f9`.

`sprezzatura-cnd.sxh3ShaV`: minimal coarse ranges+steps+equalities
(no drift/edges) fails: ranges 114+932/118+934, max 1.24, within0/0.
Confirms range projection/coarse-grid issue. Manifest pending.
Refresh active range cuts negative: 76+425/79+411, max1.37, within0.
Manifest `0071c087a5fde538911727a942b514b78baf92ab052c8f7d7107d78420064d22`.

`sprezzatura-finesupport.L6grwSEY`: true fine grids 34.56/19.2 with
dense train: seen 81.6M/152.4M; unsupported 6921/6921 both modes.
Manifest `PENDING`.
Fine support manifest `936247e3be563320abb273101b11534c6bb06d6c8b8a32088615888f1a86a8a6`.

`sprezzatura-zstart.eKJQz9Qk`: zero-projected start coarse minimal
ranges fails 118+935/118+960 max1.37 within0. Manifest pending.
Zstart manifest `73165be13a4c808bf2b88ee998ef35874ddd84bc4309696fac8a4040947b3694`.

`sprezzatura-eqld.0eSDjPgD`: long-double equality inverse/projection
attempt aborted as computationally infeasible (dense 516x516 LD ops
per cut/sweep; only ~3 polish sweeps in >30 min). No scientific result.

`sprezzatura-frozencnd.LLzZp1Yj`: frozen sample coarse minimal ranges
fails 902+953/945+935 max0.76 within0. Confirms not dense-cover issue.
Manifest pending.
Frozencnd manifest `954f86881d2b9d7cd6f027200f48bfee9d4573e20a310ed771b2d3b574481eec`.

Intermediate support: 409.6 457/460, 460.8 128/128, 512 113/115,
563.2 0/0. g512 minimal ranges fail 134+201/172+248 max0.262 within0.
Manifests pending.

`sprezzatura-fine34.4Q06yNIf`: regularized 34.56 um volumetric solve
on central 17-plane Z-slab (552.96 um thick, 34.2M nodes) using only
dense non-reserved H/V fibres + axis + uniform Laplacian lambda=1e-6
(geometric preconditioner, FP64). Controls PASS; mode 0 running.

`sprezzatura-fine34.4Q06yNIf`: exact CHOLMOD solve at 34.56 um on
5x5x0.28 mm crop (203,850 nodes, 357/355 traces, lambda=1e-4):
rel 4.07e-15/4.24e-15, train H max range 3.98e-5/4.16e-5, V max
3.61e-6/3.42e-6, H advance ratio med 0.99977. Local training fit only.
Manifest `378709a4e3e8a322e62c1016e1bbd199a012e3910b6ea1502b8cb1d091e01f06`.
Fine34 80/20 CV: val H max 0.0192/0.0190 (0/11, 0/12 >0.1), val V max
0.0029/0.0030 (0/62), 0 nonpos steps, advance ratio 0.68-0.95 (first-order
Laplacian attenuation in ~97% reg-fill pts). Manifest
`7b3270c591a8475f6e73bd48d0191ce82f5388ba400cfaade32e845ab4ee5b6a`.
Fine34 CV ablation order1 vs order2 (stratified strict_sup/reg_fill,
independent LD residual <=4.93e-15, train-only bbox): order2 cuts max
val H range 67x (0.0192->0.000289), reg_fill slope med 0.85->1.00005.
Manifest `a4679416ed12224821dcdd8f05d45a7837672a3f106d308198d3ff29370a2d34`.
Fine34 + order-2 ablation static review closed PASS (local 5x5x0.28mm scope).

`sprezzatura-ring153.kGKUbabg`: full-360 153.6um order2 CHOLMOD
negative: rel_ind <=3.25e-15, val H max 0.61 (20/535, 19/518 >0.1),
~29.4% reversals even on strict_sup, held reg_fill inverted (-0.255,
-0.005). Confirms 153.6um too coarse for 75-120um sheets; ~34.56um
physically needed. Manifest
`e7cd940a1edc261dfe91bf122165c77aa2e23665d0583c5c1f0ffbc535788827`.
Ring153 corrected static review closed PASS (manifest `6ec87c75bd72d8193471e8bd865ad45ba778968fca60ae9a1fa197d825aebacb`).

`sprezzatura-fine34w.lmzsD5Ot`: 10x10x0.14mm crop at 34.56um order2
CHOLMOD (436,600 nodes, rel_ind <=1.14e-14): 0/2056 and 0/1963
reversals, val H max 0.000222/0.000199, V max 0.000168/0.000132,
reg_fill slope med 0.99999/0.99998 (min 0.9978). Manifest
`01b13718c819fe1dd76c88c0006800ba96f612a2e3d997d0fcd295248777b018`.
Fine34w static review closed PASS (rel_ind <=1.15e-14; manifest `01b13718c819fe1dd76c88c0006800ba96f612a2e3d997d0fcd295248777b018`).

`sprezzatura-ring34.YyCvmrar`: matrix-free two-level Schwarz + active-tile
CHOLMOD at 34.56um order2 on full 360-deg 3-plane ring (3x1294x1521,
5,904,522 nodes, rel_ind <=9.05e-12; reproduces fine34w crop to 3.6e-10
turns). On strict_sup: 0/71 and 0/73 H >0.1 (max 0.0599/0.0533), 0/3183
and 0/3182 V >0.1, reversals 16/683 (2.34%) and 23/696 (3.30%), median
slope 0.9989/1.0004. On unobserved reg_fill (90.2% of 69.12um slice):
closed-loop zero circulation + free fragment offsets relax across gaps
(46.2% reversals, slope med 0.053/0.085; held_slab ABSTAIN_REG_FILL_ONLY).
Manifest `bf7fc574ed3735b72a8285198f4dba0cd77b6a8cd08e51ca8239ee33e799e5f3`.
Ring34 doc/state sync after static review (exact crop_m0 floats, peak RSS 16.1-16.5 GB / live 0.72-0.78 GB, chunk=160 crop vs 224 ring); regenerated manifest `0aedf3fb7492e374964b65e5987173f979146aaa71e53a7524268fc0de4397ad`.
Ring34 static review closed PASS (manifest `0aedf3fb7492e374964b65e5987173f979146aaa71e53a7524268fc0de4397ad`).

`sprezzatura-ring34hv.qxJGGT4U`: Ribbon-Schwarz (`SeenSolver` + `CoarseSolver`
factor=4) cut 5.90M-node 34.56um 360-deg ring memory 4.6x (16.5 GB -> 3.56-3.63 GB
peak, 3.23-3.26 GB live PCG) and runtime 4.1x (~588s -> 132-142s, rel_ind <=2.40e-11).
Uniform-density cylindrical HV frame prior (median d_perp 165.3/170.6um from 31
train >=1-turn H traces; synthetic 360 gap control PASS 0/128 rev, jump 0.977)
lifted radial separation (`seen_W_span` 106.9/103.7 turns) but degraded real Paris4
drift (val H strict_sup 9/71 and 9/73 >0.1, val H all med 0.249/0.244) because real
wrap spacing varies ~4x around the ellipse. Negative retained; manifest
`8a0f0776b2d8cc06b5059dfaf9bd5be83f968b515002aac0357584bb2a6d27b4`.
Ring34hv static review closed PASS (manifest `8a0f0776b2d8cc06b5059dfaf9bd5be83f968b515002aac0357584bb2a6d27b4`).

`sprezzatura-ring34z17.P8ZjK3R8`: 17-plane (0.55 mm) full-360 3D solve at
34.56um order2 (17x1295x1553, 34,189,295 nodes; 4 Z-slab ribbon CHOLMODs +
6x6x3 coarse, peak 13,140/13,134 MiB, rel_ind 5.18e-13/5.13e-13; 67.2%/66.6%
360-deg B-spline percolation). Pure exact objective lifted reg_fill median
edge slope 10-16x (0.053/0.085 -> 0.870/0.878; core3 0.806/0.812), reg_fill
secant du>=0.02 positive on 149/186 and 148/186 (med 0.690/0.681), cut core3
reversals from 46.2% to 28.7%/29.3%, and kept 95.6%/95.3% H traces <=0.10
(p95 0.0963/0.0970) and 100% strict_sup V <=0.10. seen_W_span 0.743/0.764
(0.55 mm truncates H before 1 turn). Manifest
`de67e6bb3ce7b18bb5dadc8a15c171c0f2f5ea02a3806b667ee43184e6c12279`.
Ring34z17 static review closed PASS (manifest `de67e6bb3ce7b18bb5dadc8a15c171c0f2f5ea02a3806b667ee43184e6c12279`).

`sprezzatura-ring34z33.U3m2yasT`: 33-plane (1.11 mm) full-360 3D solve at 34.56um
order2 (33x1309x1539, 66,480,183 nodes; 7 Z-slab ribbon CHOLMODs + 8x8x4 coarse;
merged vertex-edge operator, peak 11,624/11,568 MiB, rel_ind 2.00e-13/2.01e-13;
max train H return 1.8915/1.8924 turns; 90.3%/90.4% 360-deg B-spline percolation).
seen_W_span 2.860/2.865 turns (vs 0.74 at nz=17); reg_fill edge slope med
0.8170/0.8170 (core9 0.7488/0.7519), secant du>=0.02 positive 306/367 & 303/367
(med 0.816/0.817); held_slab slope med 0.687/0.689, secant med 0.409/0.401;
strict_sup H med 0.00038/0.00036, V 2/852 & 1/856 >0.1; sparse L2 outlier tail
28/1023 H strict_sup, 146/3690 V >0.1 (max 3.13). Manifest
`4b31bccbf1314ed542f0223291951b975faf26a1873d85503da9357475299239`.
Ring34z33 static review closed PASS after doc/state sync (manifest `9eb462d5791abf76aecdb6aee7ac4d753383aaa35f3b2d778fea68ce3a48e822`).

`sprezzatura-ring34rob.XsH3w99A`: Huber delta=0.1 turns inactive on 33-plane
training rows (all 3,154,524 vertex and edge residuals <0.1; weight_change=0;
stopped redundant with L2). Trilinear 2x2x2 support both modes completed
(rel_ind 1.05e-11/1.02e-11, peak 8,682/8,238 MiB, seen_W_span 3.347/3.378)
but did not cut validation outlier tail: H all >0.1 111/1538 & 117/1523 (vs
113/113), strict_sup H 26/1021 & 25/1018 (med 0.000283/0.000316 slightly
better), V all >0.1 153/3690 & 147/3690 (vs 146/143), strict_sup V 2/799 &
2/784 max 0.788/0.809 (vs max 0.289/0.288); reg_fill slope med 0.8369/0.841,
held secant med 0.714/0.686; held ABSTAIN_REG_FILL_ONLY. Negatives retained.
Manifest `9a367318ab1a766151f13f92a86f72b390296291c59e9480942bb743334caed7`.
Ring34rob static review closed PASS (Huber delta=0.1 inactive + trilinear no tail cut; manifest `9a367318ab1a766151f13f92a86f72b390296291c59e9480942bb743334caed7`).
