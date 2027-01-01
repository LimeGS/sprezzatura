import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { listResources } from "../api/resources";
import { newIdempotencyKey } from "../api/idempotency";
import type { InputCoverage, Plan, Recipe, Run } from "../api/types";
import { Badge, Button, ErrorNotice, Field, Input, Loading, PageHeader, Select, stateTone, useProject } from "../ui";
import { Link, navigate } from "../router";
import { PUBLIC_SCANS, publicScanKey } from "../publicScans";
import { RoiPicker, boundedRoi, emptyRoi } from "./RoiPicker";
import { RadioGroup, RadioGroupItem } from "../components/ui/radio-group";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "../components/ui/collapsible";
import { ActiveRuns } from "./Runs";
import { Check, ChevronDown, ArrowRight, TriangleAlert } from "lucide-react";
import { defaultRunName } from "./screenHelpers";

type TaskId = "full" | "section" | "demo";
type Source = "scan" | "demo";
type Region = "full" | "section";
type ObservationMode = "infer" | "reuse";
type CustomKind = "none" | "afv" | "lasagna" | "both" | "prepared";

const TITLES: Record<TaskId, string> = { full: "Full scroll", section: "Specific section", demo: "Offline demo" };

const CUSTOM_RECIPES: Partial<Record<CustomKind, string>> = {
  afv: "ct.run.afv.qual-v2.native",
  lasagna: "ct.run.lasagna.qual-v2.native",
  both: "ct.run.afv-lasagna.qual-v2.native",
  prepared: "ct.run.afv-lasagna.qual-v2.native",
};

/** One numbered step of the builder; its summary shows once the step is complete. */
function Step({
  id,
  number,
  title,
  done,
  summary,
  children,
}: {
  id: string;
  number: number;
  title: string;
  done: boolean;
  summary?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section
      id={id}
      aria-labelledby={`${id}-title`}
      className="scroll-mt-[var(--scroll-offset-top)] rounded-xl border border-border bg-card/60 p-5"
    >
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <span
          aria-hidden="true"
          className={`flex size-7 shrink-0 items-center justify-center rounded-full text-sm font-semibold ${
            done ? "bg-teal-300 text-stone-950" : "border border-stone-400 text-stone-200"
          }`}
        >
          {done ? <Check className="size-4" /> : number}
        </span>
        <h2 id={`${id}-title`} className="text-lg font-semibold tracking-tight">
          {title}
        </h2>
        {summary ? <span className="min-w-0 truncate text-sm text-muted-foreground">{summary}</span> : null}
      </div>
      <div className="space-y-4">{children}</div>
    </section>
  );
}

/** Infer / Reuse choice for one observation input. */
export function ObservationRow({
  label,
  detail,
  mode,
  onMode,
  children,
  inferChildren,
}: {
  label: string;
  detail: string;
  mode: ObservationMode;
  onMode: (mode: ObservationMode) => void;
  children: ReactNode;
  inferChildren?: ReactNode;
}) {
  return (
    <div className="grid gap-3 rounded-lg border border-border p-4 md:grid-cols-[minmax(0,1fr)_auto_minmax(0,1.3fr)] md:items-center">
      <div>
        <p className="font-medium text-stone-100">{label}</p>
        <p className="text-xs text-muted-foreground">{detail}</p>
      </div>
      <RadioGroup
        aria-label={label}
        value={mode}
        onValueChange={(value) => onMode(value as ObservationMode)}
        className="flex gap-2"
      >
        {(["infer", "reuse"] as const).map((value) => (
          <label
            key={value}
            className={`flex min-h-10 flex-1 cursor-pointer items-center justify-center gap-2 rounded-md border px-3 text-sm whitespace-nowrap has-[:focus-visible]:border-ring has-[:focus-visible]:ring-[3px] has-[:focus-visible]:ring-ring/50 ${
              mode === value ? "border-white bg-secondary font-medium" : "border-border hover:border-stone-500"
            }`}
          >
            <RadioGroupItem
              value={value}
              aria-label={value === "infer" ? "Infer from CT" : "Reuse imported"}
              className="sr-only"
            />
            {value === "infer" ? "Infer from CT" : "Reuse imported"}
          </label>
        ))}
      </RadioGroup>
      <div>
        {mode === "reuse"
          ? children
          : (inferChildren ?? <p className="text-xs text-muted-foreground">Inferred during the run.</p>)}
      </div>
    </div>
  );
}

export function SimpleScreen() {
  const { project, role } = useProject();
  const canOperate = role === "operator" || role === "admin";

  const resources = useQuery({
    queryKey: ["resources", project.id],
    queryFn: () => listResources(project.id),
  });

  const [source, setSource] = useState<Source>("scan");
  const [region, setRegion] = useState<Region>("full");
  const [lasagnaMode, setLasagnaMode] = useState<ObservationMode>("infer");
  const [fibreMode, setFibreMode] = useState<ObservationMode>("infer");
  // Lasagna prediction output reduction per axis; "" keeps the CLI default (cos 2, grad_mag 4, normals 4).
  const [lasagnaDensity, setLasagnaDensity] = useState({ cos: "", gradMag: "", normals: "" });
  const [usePrepared, setUsePrepared] = useState(false);
  const [ctSelection, setCtSelection] = useState("");
  const [afvRevision, setAfvRevision] = useState("");
  const [lasagnaRevision, setLasagnaRevision] = useState("");
  const [preparedRevision, setPreparedRevision] = useState("");
  const [fieldSpacingUm, setFieldSpacingUm] = useState("");
  const [nonconvergencePolicy, setNonconvergencePolicy] = useState("fail");
  const [rtol, setRtol] = useState("0.000001");
  const [maxiter, setMaxiter] = useState("2000");
  const [coarseFactor, setCoarseFactor] = useState("0");
  const [sweeps, setSweeps] = useState("4");
  const [fibreWeight, setFibreWeight] = useState("1");
  const [seedStride, setSeedStride] = useState("8");
  const [pairScope, setPairScope] = useState("");
  const [fieldPrior, setFieldPrior] = useState("");
  const [priorCalibration, setPriorCalibration] = useState("");
  const [fieldOrientation, setFieldOrientation] = useState("");
  const [roi, setRoi] = useState<Record<string, string>>(() => emptyRoi());
  const [plan, setPlan] = useState<Plan | null>(null);
  const [regionChoice, setRegionChoice] = useState({ key: "", index: 0 });
  const [runName, setRunName] = useState(() => defaultRunName(TITLES.full));
  const [idempotencyKey, setIdempotencyKey] = useState(newIdempotencyKey);

  const task: TaskId = source === "demo" ? "demo" : region;
  const customKind: CustomKind = usePrepared
    ? "prepared"
    : lasagnaMode === "reuse" && fibreMode === "reuse"
      ? "both"
      : lasagnaMode === "reuse"
        ? "lasagna"
        : fibreMode === "reuse"
          ? "afv"
          : "none";

  const available = useMemo(
    () =>
      (resources.data?.resources ?? []).filter(
        (resource) => resource.status === "AVAILABLE" && resource.latest_revision_id,
      ),
    [resources.data],
  );
  const cts = available.filter((resource) => resource.kind === "ct");
  const afvs = available.filter((resource) => ["fibres_afv", "afv_descriptor"].includes(resource.kind));
  const lasagnas = available.filter((resource) =>
    ["receipt", "bundle_manifest", "directory_bundle"].includes(resource.kind),
  );
  const prepareds = available.filter((resource) => resource.kind === "prepared_asset");

  const recipeId =
    task === "demo" ? "ct.demo.classical" : (CUSTOM_RECIPES[customKind] ?? "ct.run.ct-only.qual-v2.native");

  const usesPrepared = task !== "demo" && customKind === "prepared";
  const needsCt = task !== "demo" && !usesPrepared;
  const recipeDetail = useQuery({
    queryKey: ["recipe", recipeId],
    queryFn: ({ signal }) =>
      api<Recipe>("recipe_detail_v1_recipes__recipe_id__get", { path: { recipe_id: recipeId }, signal }),
    enabled: task !== "demo",
    staleTime: Infinity,
  });
  // Offer two-level Schwarz only when the pinned contract has the flag.
  const supportsCoarse = Boolean(recipeDetail.data?.parameters.properties?.field_coarse_factor);
  const priorRuns = useQuery({
    queryKey: ["runs", project.id, "prior"],
    queryFn: () =>
      api<{ runs: Run[] }>("list_runs_v1_projects__project_id__runs_get", {
        path: { project_id: project.id },
        query: { limit: 100 },
      }),
  });
  const completedRuns = (priorRuns.data?.runs ?? []).filter(
    (run) => run.state === "COMPLETED" && run.operation_id === "wf.run",
  );
  const solverReady =
    Number.isFinite(Number(rtol)) &&
    Number(rtol) > 0 &&
    [maxiter, sweeps].every((value) => Number.isSafeInteger(Number(value)) && Number(value) > 0) &&
    fibreWeight.trim() !== "" &&
    Number.isFinite(Number(fibreWeight)) &&
    Number(fibreWeight) >= 0 &&
    Number.isSafeInteger(Number(seedStride)) &&
    Number(seedStride) > 0;
  const automaticPreparation = needsCt && customKind === "both";
  const fieldSpacingUmReady =
    (!automaticPreparation && fieldSpacingUm.trim() === "") ||
    (Number.isFinite(Number(fieldSpacingUm)) && Number(fieldSpacingUm) > 0);
  const needsAfv = needsCt && (customKind === "afv" || customKind === "both");
  const needsLasagna = needsCt && (customKind === "lasagna" || customKind === "both");
  const publicCt = useMemo(
    () => PUBLIC_SCANS.find((scan) => publicScanKey(scan) === ctSelection) ?? null,
    [ctSelection],
  );
  const importedCt = cts.find((resource) => `r:${resource.latest_revision_id ?? ""}` === ctSelection) ?? null;
  // An imported copy of a public scan gets the same 3D preview; the request still uses the imported CT.
  const previewScan = useMemo(() => {
    if (publicCt) return publicCt;
    if (!importedCt) return null;
    const text = `${importedCt.name} ${importedCt.source?.uri ?? ""}`;
    return PUBLIC_SCANS.find((scan) => text.includes(scan.scan) && text.includes(scan.scroll)) ?? null;
  }, [publicCt, importedCt]);
  const ctRevision = ctSelection.startsWith("r:") ? ctSelection.slice(2) : "";
  const roiValues = ["z0", "z1", "y0", "y1", "x0", "x1"].map((key) => roi[key].trim());
  const roiReady =
    task !== "section" || usesPrepared || roiValues.every((value) => value !== "" && Number.isInteger(Number(value)));
  const scanReady = task === "demo" || usesPrepared || ctSelection !== "";
  const observationsReady =
    (!needsAfv || afvRevision !== "") &&
    (!needsLasagna || lasagnaRevision !== "") &&
    (!usesPrepared || preparedRevision !== "");
  const fieldStepReady = task === "demo" || ((usesPrepared || fieldSpacingUmReady) && solverReady);
  const inputsReady = scanReady && roiReady && observationsReady && fieldStepReady;

  useEffect(() => {
    setPlan(null);
  }, [
    project.id,
    task,
    customKind,
    ctSelection,
    afvRevision,
    lasagnaRevision,
    preparedRevision,
    fieldSpacingUm,
    roi,
    nonconvergencePolicy,
    rtol,
    maxiter,
    sweeps,
    coarseFactor,
  ]);

  const inputRevisions = useMemo(() => {
    const revisions: Record<string, string> = {};
    if (needsCt && ctRevision) revisions.source = ctRevision;
    if (needsAfv) revisions.fibres = afvRevision;
    if (needsLasagna) revisions.lasagna_input = lasagnaRevision;
    return revisions;
  }, [needsCt, needsAfv, needsLasagna, ctRevision, afvRevision, lasagnaRevision]);

  const coverageNeeded = needsAfv || needsLasagna;
  // A remote reference to a public scan cannot be resolved as a coverage source; use the catalog entry.
  const coverageScan = publicCt ?? (previewScan && /^https?:/.test(importedCt?.source?.uri ?? "") ? previewScan : null);
  const coverageParameters =
    coverageScan && needsCt
      ? { scroll: coverageScan.scroll, scan: coverageScan.scan, voxel_um: coverageScan.voxel_um }
      : {};
  const coverageRevisions = useMemo(() => {
    if (!coverageScan || publicCt) return inputRevisions;
    const { source: _source, ...rest } = inputRevisions;
    return rest;
  }, [coverageScan, publicCt, inputRevisions]);
  const coverageKey = JSON.stringify([project.id, coverageRevisions, coverageParameters]);
  const coverageEnabled = coverageNeeded && !!ctSelection && Object.values(inputRevisions).every(Boolean);
  const coverageQuery = useQuery({
    queryKey: ["input-coverage", coverageKey],
    enabled: coverageEnabled,
    queryFn: ({ signal }) =>
      api<InputCoverage>("input_coverage_v1_projects__project_id__input_coverage_post", {
        path: { project_id: project.id },
        signal,
        body: { parameters: coverageParameters, input_revisions: coverageRevisions },
      }),
  });
  const coverage = coverageEnabled ? coverageQuery.data : undefined;
  const regionIndex = regionChoice.key === coverageKey ? regionChoice.index : 0;
  const limits = coverage?.status === "known" ? coverage.regions[regionIndex] : undefined;
  const limitsKey = JSON.stringify(limits);
  useEffect(() => {
    if (limits) setRoi((previous) => boundedRoi(task === "full" ? emptyRoi() : previous, limits));
    // The bounds, not each numeric keystroke, trigger automatic adjustment.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [coverageKey, limitsKey, task]);
  const coverageReady =
    !coverageNeeded ||
    (!!limits &&
      roiValues.every(
        (value, i) =>
          value !== "" &&
          Number.isInteger(Number(value)) &&
          Number(value) >= limits[Math.floor(i / 2) * 2] &&
          Number(value) <= limits[Math.floor(i / 2) * 2 + 1],
      ) &&
      [0, 2, 4].every((i) => Number(roiValues[i]) < Number(roiValues[i + 1])));
  const canPreflight = canOperate && inputsReady && coverageReady && (!coverageNeeded || !coverageQuery.isFetching);

  const parameters = useMemo(() => {
    const values: Record<string, unknown> = {};
    if (task === "demo") return values;
    values.until = "field";
    values.nonconvergence_policy = nonconvergencePolicy;
    values.rtol = Number(rtol);
    values.maxiter = Number(maxiter);
    values.sweeps = Number(sweeps);
    if (Number(fibreWeight) !== 1) values.fibre_weight = Number(fibreWeight);
    if (Number(seedStride) !== 8) values.seed_stride = Number(seedStride);
    if (pairScope) values.field_pair_scope = pairScope;
    if (fieldPrior) {
      values.field_prior = fieldPrior;
      if (priorCalibration) values.field_prior_calibration = priorCalibration;
      if (fieldOrientation) values.field_orientation = fieldOrientation;
    }
    if (supportsCoarse && coarseFactor !== "0") values.field_coarse_factor = Number(coarseFactor);
    if (usesPrepared) return { ...values, prepared_asset_revision_id: preparedRevision };
    if (fieldSpacingUm.trim() !== "") values.field_spacing_um = Number(fieldSpacingUm);
    if (needsCt && lasagnaMode === "infer") {
      if (lasagnaDensity.cos) values.lasagna_cos_downsample = Number(lasagnaDensity.cos);
      if (lasagnaDensity.gradMag) values.lasagna_grad_mag_downsample = Number(lasagnaDensity.gradMag);
      if (lasagnaDensity.normals) {
        values.lasagna_nx_downsample = Number(lasagnaDensity.normals);
        values.lasagna_ny_downsample = Number(lasagnaDensity.normals);
      }
    }
    if (publicCt) {
      values.scroll = publicCt.scroll;
      values.scan = publicCt.scan;
      values.voxel_um = publicCt.voxel_um;
      values.ct_mode = "stream";
    }
    if (task === "section" || (needsCt && coverageNeeded)) values.roi = roiValues.map(Number);
    return values;
  }, [
    task,
    usesPrepared,
    preparedRevision,
    needsCt,
    coverageNeeded,
    roiValues,
    publicCt,
    fieldSpacingUm,
    lasagnaMode,
    lasagnaDensity,
    nonconvergencePolicy,
    rtol,
    maxiter,
    sweeps,
    fibreWeight,
    seedStride,
    pairScope,
    fieldPrior,
    priorCalibration,
    fieldOrientation,
    supportsCoarse,
    coarseFactor,
  ]);

  const requestKey = JSON.stringify([project.id, recipeId, parameters, inputRevisions]);
  const currentRequest = useRef(requestKey);
  currentRequest.current = requestKey;
  const createPlan = useMutation({
    mutationFn: async () => {
      const key = requestKey;
      const result = await api<Plan>("create_plan_v1_projects__project_id__plans_post", {
        path: { project_id: project.id },
        body: { recipe_id: recipeId, parameters, input_revisions: inputRevisions },
      });
      return { result, key };
    },
    onSuccess: ({ result, key }) => {
      if (key !== currentRequest.current) return;
      setPlan(result);
      setIdempotencyKey(newIdempotencyKey());
    },
  });

  const createRun = useMutation({
    mutationFn: () =>
      api<Run>("create_run_v1_projects__project_id__runs_post", {
        path: { project_id: project.id },
        headers: { "Idempotency-Key": idempotencyKey },
        body: {
          name: runName.trim() || TITLES[task],
          recipe_id: recipeId,
          parameters,
          input_revisions: inputRevisions,
          plan_id: plan?.id,
        },
      }),
    onSuccess: (run) => navigate(`/runs/${run.id}`),
  });

  if (resources.isPending) return <Loading label="Loading assets" />;
  if (resources.error) return <ErrorNotice error={resources.error} onRetry={() => void resources.refetch()} />;

  const retitle = (next: TaskId) => setRunName(defaultRunName(TITLES[next]));
  const selectSource = (next: Source) => {
    setSource(next);
    retitle(next === "demo" ? "demo" : region);
  };
  const selectRegion = (next: Region) => {
    setRegion(next);
    retitle(next);
  };

  // Plain-language summaries, shown on each step and in the review.
  const scanSummary =
    task === "demo"
      ? "Synthetic CT, no files needed"
      : usesPrepared
        ? "From the prepared asset set"
        : publicCt
          ? `${publicCt.scroll} · ${publicCt.scan} · ${publicCt.voxel_um} µm · public S3`
          : importedCt
            ? `${importedCt.name} · imported`
            : "";
  const roiSummary = roiValues.every((value) => value !== "")
    ? `Z ${roiValues[0]}–${roiValues[1]} · Y ${roiValues[2]}–${roiValues[3]} · X ${roiValues[4]}–${roiValues[5]}`
    : "";
  const regionSummary = usesPrepared
    ? "Fixed by the prepared asset set"
    : task === "section"
      ? roiSummary
      : limits && roiSummary
        ? `Full covered region · ${roiSummary}`
        : "Whole scan";
  const observationLabel = (mode: ObservationMode) => (mode === "reuse" ? "reused" : "inferred");
  const observationsSummary = usesPrepared
    ? "Prepared asset set"
    : `Lasagna ${observationLabel(lasagnaMode)} · fibres ${observationLabel(fibreMode)}`;
  const spacingText = fieldSpacingUm.trim() ? `${fieldSpacingUm.trim()} µm` : "observation spacing";
  const solverSummary = `${nonconvergencePolicy === "fail" ? "fail on nonconvergence" : "continue on nonconvergence"} · rtol ${rtol} · ${maxiter} it/block · ${sweeps} sweeps · fibre weight ${fibreWeight} · seed stride ${seedStride} · pairs ${pairScope || "block"}${fieldPrior ? " · prior" : ""} · coarse ${coarseFactor === "0" ? "off" : `×${coarseFactor}`}`;
  const lower = (text: string) => text.charAt(0).toLowerCase() + text.slice(1);

  const missing: string[] = [];
  if (!scanReady) missing.push("choose a CT source (step 1)");
  if (!roiReady) missing.push("fill the region bounds (step 2)");
  if (needsLasagna && !lasagnaRevision) missing.push("choose the Lasagna input (step 3)");
  if (needsAfv && !afvRevision) missing.push("choose the AFV (step 3)");
  if (usesPrepared && !preparedRevision) missing.push("choose the prepared asset set (step 1)");
  if (task !== "demo" && !usesPrepared && !fieldSpacingUmReady) missing.push("enter a valid field spacing (step 4)");
  if (task !== "demo" && !solverReady) missing.push("fix the solver settings (step 4)");
  if (inputsReady && coverageNeeded && !coverageQuery.isFetching && !coverageReady)
    missing.push("keep the region inside the covered bounds (step 2)");

  const pipeline =
    task === "demo"
      ? ["Synthetic CT", "Prediction", "Fibres", "Field"]
      : usesPrepared
        ? ["Prepared assets", "Field"]
        : [
            publicCt ? "CT stream" : "CT",
            `Lasagna · ${observationLabel(lasagnaMode)}`,
            `Fibres · ${observationLabel(fibreMode)}`,
            "Field",
          ];

  const regionDone = scanReady && roiReady && (!coverageNeeded || coverageReady);
  // Each step appears once the steps before it are complete.
  const showRegion = task !== "demo" && scanReady;
  const showObservations = showRegion && roiReady;
  const showField = showObservations && observationsReady;
  const showReview = task === "demo" || (showField && fieldStepReady);
  const steps = [
    { id: "step-scan", title: "Scan", done: scanReady, shown: true },
    ...(task === "demo"
      ? []
      : [
          { id: "step-region", title: "Region", done: regionDone, shown: showRegion },
          { id: "step-observations", title: "Observations", done: observationsReady, shown: showObservations },
          { id: "step-field", title: "Field", done: fieldStepReady, shown: showField },
        ]),
    { id: "step-review", title: "Review and start", done: plan?.state === "READY", shown: showReview },
  ];

  const regionNotes =
    coverageNeeded && coverageEnabled ? (
      <div className="space-y-2 text-xs text-amber-100/80" aria-live="polite">
        {coverageQuery.isFetching ? <p>Checking input coverage…</p> : null}
        {coverageQuery.error ? (
          <ErrorNotice error={coverageQuery.error} onRetry={() => void coverageQuery.refetch()} />
        ) : null}
        {coverage?.errors.map((issue) => (
          <p key={issue.code + issue.field_path}>{issue.message}</p>
        ))}
        {limits ? (
          <>
            <p>
              ROI limited by {coverage?.inputs.map((input) => input.name).join(" + ")}. Bounds were adjusted to declared
              shared coverage.
            </p>
            {task === "full" ? (
              <p>Full scroll is restricted to the selected covered region, not the entire CT.</p>
            ) : null}
            {coverage && coverage.regions.length > 1 ? (
              <Field label="Covered region" hint="one declared box at a time; gaps are never bridged">
                <Select
                  value={String(regionIndex)}
                  onChange={(event) => {
                    const index = Number(event.target.value);
                    setRegionChoice({ key: coverageKey, index });
                    setRoi(boundedRoi(emptyRoi(), coverage.regions[index]));
                  }}
                >
                  {coverage.regions.map((box, index) => (
                    <option key={index} value={index}>
                      {index + 1}: Z {box[0]}–{box[1]}, Y {box[2]}–{box[3]}, X {box[4]}–{box[5]}
                    </option>
                  ))}
                </Select>
              </Field>
            ) : null}
          </>
        ) : null}
      </div>
    ) : null;

  const choiceCard = (selected: boolean) =>
    `relative flex cursor-pointer flex-col rounded-lg border p-3 pr-10 transition-colors ${
      selected ? "border-white bg-secondary" : "border-border bg-card/50 hover:border-stone-500"
    }`;

  return (
    <div className="space-y-4">
      <PageHeader
        title="Workflow builder"
        description="Build a winding field: CT → Lasagna → Fibres → Field. Defaults work for most runs."
      />

      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_17rem]">
        <div className="min-w-0 space-y-4">
          <Step id="step-scan" number={1} title="Scan" done={scanReady} summary={scanReady ? scanSummary : undefined}>
            <RadioGroup
              aria-label="Source"
              value={source}
              onValueChange={(value) => selectSource(value as Source)}
              className="grid gap-2 sm:grid-cols-2"
            >
              {(
                [
                  ["scan", "Scroll CT", "A public or imported CT volume."],
                  ["demo", "Offline demo", "Synthetic CT that checks the installation. No files needed."],
                ] as const
              ).map(([value, title, blurb]) => (
                <label key={value} className={choiceCard(source === value)}>
                  <span className="font-medium">{title}</span>
                  <span className="mt-1 text-xs leading-5 text-stone-300">{blurb}</span>
                  <RadioGroupItem
                    value={value}
                    aria-label={title}
                    className="absolute top-4 right-4 border-stone-400"
                  />
                </label>
              ))}
            </RadioGroup>
            {needsCt ? (
              <Field label="CT source">
                <Select
                  value={ctSelection}
                  onChange={(event) => {
                    setCtSelection(event.target.value);
                    setRoi(emptyRoi());
                  }}
                >
                  <option value="">select a CT…</option>
                  {cts.length ? (
                    <optgroup label="Imported">
                      {cts.map((resource) => (
                        <option key={resource.latest_revision_id} value={`r:${resource.latest_revision_id ?? ""}`}>
                          {resource.name} · {resource.kind}
                        </option>
                      ))}
                    </optgroup>
                  ) : null}
                  <optgroup label="Public S3 catalog · Qual V2 spacing">
                    {PUBLIC_SCANS.map((scan) => (
                      <option key={publicScanKey(scan)} value={publicScanKey(scan)}>
                        {scan.scroll} · {scan.volume}
                      </option>
                    ))}
                  </optgroup>
                </Select>
              </Field>
            ) : null}
            {prepareds.length ? (
              <Collapsible defaultOpen={usePrepared} className="rounded-lg border border-border">
                <CollapsibleTrigger className="flex min-h-11 w-full items-center gap-3 px-4 py-2 text-left text-sm [&[data-state=open]>svg]:rotate-180">
                  <span className="font-medium">Advanced · use a prepared asset set</span>
                  <span className="text-xs text-muted-foreground">{usePrepared ? "On" : "Off"}</span>
                  <ChevronDown className="ml-auto size-4" aria-hidden="true" />
                </CollapsibleTrigger>
                <CollapsibleContent className="space-y-3 border-t border-border p-4">
                  <label className="flex items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      checked={usePrepared}
                      onChange={(event) => setUsePrepared(event.target.checked)}
                    />
                    Use a prepared asset set (skips preparation; it fixes CT, region and observations)
                  </label>
                  {usePrepared ? (
                    <Field
                      label="Prepared asset set"
                      hint="ROI and spacing are fixed by the import; preparation is reused."
                    >
                      <Select
                        aria-label="Prepared asset set"
                        value={preparedRevision}
                        onChange={(event) => setPreparedRevision(event.target.value)}
                      >
                        <option value="">Select prepared assets…</option>
                        {prepareds.map((item) => (
                          <option key={item.id} value={item.latest_revision_id ?? ""}>
                            {item.name}
                          </option>
                        ))}
                      </Select>
                    </Field>
                  ) : null}
                  <Link to="/resources" className="block text-xs underline">
                    Prepare assets in Assets
                  </Link>
                </CollapsibleContent>
              </Collapsible>
            ) : null}
            {task === "demo" ? (
              <p className="text-sm text-muted-foreground">
                Builds a small synthetic CT and runs the full pipeline on it. Nothing else to choose: go to Review and
                start.
              </p>
            ) : null}
          </Step>

          {showRegion ? (
            <Step
              id="step-region"
              number={2}
              title="Region"
              done={regionDone}
              summary={regionDone ? regionSummary : undefined}
            >
              <RadioGroup
                aria-label="Region"
                value={region}
                onValueChange={(value) => selectRegion(value as Region)}
                className="grid gap-2 sm:grid-cols-2"
              >
                {(
                  [
                    ["full", "Full scroll", "Whole scan, or the region your inputs cover."],
                    ["section", "Specific section", "Limit processing to a Z / Y / X box."],
                  ] as const
                ).map(([value, title, blurb]) => (
                  <label key={value} className={choiceCard(region === value)}>
                    <span className="font-medium">{title}</span>
                    <span className="mt-1 text-xs leading-5 text-stone-300">{blurb}</span>
                    <RadioGroupItem
                      value={value}
                      aria-label={title}
                      className="absolute top-4 right-4 border-stone-400"
                    />
                  </label>
                ))}
              </RadioGroup>
              {usesPrepared ? (
                <p className="text-xs text-muted-foreground">The prepared asset set fixes the region and spacing.</p>
              ) : null}
              {regionNotes}
              <RoiPicker
                scan={needsCt ? previewScan : null}
                roi={roi}
                onChange={setRoi}
                limits={needsCt ? limits : undefined}
                coverage={needsCt && !coverageQuery.isFetching && !coverageQuery.isError ? coverage : undefined}
                previewOnly={!needsCt || (task === "full" && !limits)}
              />
              {needsCt && ctRevision && !previewScan ? (
                <p className="text-[11px] text-stone-400">
                  This imported CT matches no public S3 scan, so it has no 3D preview; type its exact voxel bounds.
                </p>
              ) : null}
            </Step>
          ) : null}

          {showObservations ? (
            <Step
              id="step-observations"
              number={3}
              title="Observations"
              done={observationsReady}
              summary={observationsSummary}
            >
              <p className="text-sm text-muted-foreground">
                The field is solved from sheet surfaces (Lasagna) and fibres. Studio infers them from the CT, or reuses
                inputs you imported.
              </p>
              {!usePrepared ? (
                <>
                  <ObservationRow
                    label="Sheet surfaces (Lasagna)"
                    detail="Local manifest or streaming URL"
                    mode={lasagnaMode}
                    onMode={setLasagnaMode}
                    inferChildren={
                      <div className="space-y-1.5">
                        <p className="text-xs text-muted-foreground">
                          Channel density: output reduction per axis (1 = CT resolution). Finer costs more disk and
                          time.
                        </p>
                        <div className="grid grid-cols-3 gap-2">
                          {(
                            [
                              ["cos", "cos", 2],
                              ["gradMag", "grad_mag", 4],
                              ["normals", "normals (nx, ny)", 4],
                            ] as const
                          ).map(([key, label, fallback]) => (
                            <Field key={key} label={label}>
                              <Select
                                aria-label={`Lasagna ${label} density`}
                                value={lasagnaDensity[key]}
                                onChange={(event) =>
                                  setLasagnaDensity((previous) => ({ ...previous, [key]: event.target.value }))
                                }
                              >
                                <option value="">default · 1/{fallback}</option>
                                {[1, 2, 4, 8].map((factor) => (
                                  <option key={factor} value={String(factor)}>
                                    {factor === 1 ? "full" : `1/${factor}`}
                                  </option>
                                ))}
                              </Select>
                            </Field>
                          ))}
                        </div>
                      </div>
                    }
                  >
                    <label className="block">
                      <span className="sr-only">Lasagna input</span>
                      <Select value={lasagnaRevision} onChange={(event) => setLasagnaRevision(event.target.value)}>
                        <option value="">select a Lasagna input…</option>
                        {lasagnas.map((resource) => (
                          <option key={resource.latest_revision_id} value={resource.latest_revision_id ?? ""}>
                            {resource.name} · {resource.kind}
                          </option>
                        ))}
                      </Select>
                    </label>
                    {!lasagnas.length ? (
                      <p className="mt-1 text-xs text-amber-200/70">
                        No Lasagna input imported.{" "}
                        <Link to="/resources" className="underline">
                          Import a local manifest or streaming URL
                        </Link>
                        .
                      </p>
                    ) : null}
                  </ObservationRow>
                  <ObservationRow
                    label="Fibres (AFV)"
                    detail="From the same CT acquisition"
                    mode={fibreMode}
                    onMode={setFibreMode}
                  >
                    <label className="block">
                      <span className="sr-only">AFV</span>
                      <Select value={afvRevision} onChange={(event) => setAfvRevision(event.target.value)}>
                        <option value="">select an AFV…</option>
                        {afvs.map((resource) => (
                          <option key={resource.latest_revision_id} value={resource.latest_revision_id ?? ""}>
                            {resource.name} · {resource.kind}
                          </option>
                        ))}
                      </Select>
                    </label>
                    {!afvs.length ? (
                      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-yellow-300">
                        <TriangleAlert className="size-4 shrink-0" aria-hidden="true" />
                        <span className="font-semibold">No AFV imported.</span>
                        <Link to="/resources" className="underline">
                          Import AFV
                        </Link>
                      </div>
                    ) : null}
                  </ObservationRow>
                </>
              ) : null}

              <p className="text-xs text-muted-foreground">
                Already have a field (.npy)?{" "}
                <Link to="/mesh-extractor" className="underline">
                  Extract meshes from it in the Mesh extractor
                </Link>
                .
              </p>
            </Step>
          ) : null}

          {showField ? (
            <Step
              id="step-field"
              number={4}
              title="Field"
              done={fieldStepReady}
              summary={usesPrepared ? `${sweeps} sweeps` : `${spacingText} · ${sweeps} sweeps`}
            >
              {!usesPrepared ? (
                <div className="max-w-xl">
                  <Field label="Field spacing (µm)">
                    <Input
                      aria-label="Field spacing (µm)"
                      required={automaticPreparation}
                      aria-describedby="field-spacing-um-help"
                      aria-invalid={!fieldSpacingUmReady}
                      inputMode="decimal"
                      placeholder={
                        automaticPreparation ? "Required: field spacing in µm" : "Default: observation spacing"
                      }
                      value={fieldSpacingUm}
                      onChange={(event) => setFieldSpacingUm(event.target.value)}
                    />
                  </Field>
                  <p id="field-spacing-um-help" className="mt-2 text-xs text-muted-foreground">
                    {automaticPreparation
                      ? "Choose a positive field spacing in micrometres. Larger values make a coarser field. Preparation runs automatically for the selected AFV, Lasagna and region, reusing compatible validated results when available."
                      : "Optional positive grid spacing in micrometres. Larger values make a coarser field; empty uses observation spacing. Does not change CT/Qual V2 sampling."}
                  </p>
                  {!fieldSpacingUmReady ? (
                    <p role="alert" className="mt-2 text-xs text-rose-300">
                      {automaticPreparation
                        ? "Enter a finite spacing greater than zero."
                        : "Enter a finite spacing greater than zero, or leave it empty."}
                    </p>
                  ) : null}
                </div>
              ) : null}
              <Collapsible defaultOpen={!solverReady} className="rounded-lg border border-border">
                <CollapsibleTrigger className="flex min-h-11 w-full flex-wrap items-center gap-x-3 gap-y-1 px-4 py-2 text-left text-sm [&[data-state=open]>svg]:rotate-180">
                  <span className="font-medium">Advanced · solver</span>
                  <span className="text-xs text-muted-foreground">{solverSummary}</span>
                  <ChevronDown className="ml-auto size-4" aria-hidden="true" />
                </CollapsibleTrigger>
                <CollapsibleContent className="space-y-3 border-t border-border p-4">
                  <div className="grid gap-3 sm:grid-cols-2">
                    <Field label="On nonconvergence">
                      <Select
                        aria-label="On nonconvergence"
                        value={nonconvergencePolicy}
                        onChange={(event) => setNonconvergencePolicy(event.target.value)}
                      >
                        <option value="fail">Fail at the first nonconverged block</option>
                        <option value="continue">Continue all blocks and sweeps</option>
                      </Select>
                    </Field>
                    <Field label="Relative residual tolerance">
                      <Input
                        aria-label="Relative residual tolerance"
                        inputMode="decimal"
                        value={rtol}
                        onChange={(event) => setRtol(event.target.value)}
                      />
                    </Field>
                    <Field label="Iterations per block">
                      <Input
                        aria-label="Iterations per block"
                        inputMode="numeric"
                        value={maxiter}
                        onChange={(event) => setMaxiter(event.target.value)}
                      />
                    </Field>
                    <Field label="Sweeps">
                      <Input
                        aria-label="Sweeps"
                        inputMode="numeric"
                        value={sweeps}
                        onChange={(event) => setSweeps(event.target.value)}
                      />
                    </Field>
                    <Field
                      label="Fibre weight"
                      hint="Weight of the fibre constraints against the sheet observations (CLI default 1)."
                    >
                      <Input
                        aria-label="Fibre weight"
                        inputMode="decimal"
                        value={fibreWeight}
                        onChange={(event) => setFibreWeight(event.target.value)}
                      />
                    </Field>
                    <Field
                      label="Fibre seed stride"
                      hint="Spacing of fibre seeds in observation samples (CLI default 8). Smaller gives more fibres and constraints."
                    >
                      <Input
                        aria-label="Fibre seed stride"
                        inputMode="numeric"
                        value={seedStride}
                        onChange={(event) => setSeedStride(event.target.value)}
                      />
                    </Field>
                    <Field
                      label="Fibre pair scope"
                      hint="Where fibre pairs are sampled: inside each block (default) or across blocks (experimental)."
                    >
                      <Select
                        aria-label="Fibre pair scope"
                        value={pairScope}
                        onChange={(event) => setPairScope(event.target.value)}
                      >
                        <option value="">default · block</option>
                        <option value="block">block</option>
                        <option value="global">global (experimental)</option>
                      </Select>
                    </Field>
                    <Field
                      label="Field prior"
                      hint="A completed field run that seeds and gauges this one, e.g. a coarse run for a fine field. Same frame."
                    >
                      <Select
                        aria-label="Field prior"
                        value={fieldPrior}
                        onChange={(event) => setFieldPrior(event.target.value)}
                      >
                        <option value="">none</option>
                        {completedRuns.map((run) => (
                          <option key={run.id} value={`run:${run.id}`}>
                            {run.name}
                          </option>
                        ))}
                      </Select>
                    </Field>
                    {fieldPrior ? (
                      <>
                        <Field
                          label="Prior calibration"
                          hint="Sheet orientation and spacing: estimated in this ROI (own) or taken from the prior."
                        >
                          <Select
                            aria-label="Prior calibration"
                            value={priorCalibration}
                            onChange={(event) => setPriorCalibration(event.target.value)}
                          >
                            <option value="">default · own</option>
                            <option value="own">own</option>
                            <option value="inherit">inherit</option>
                          </Select>
                        </Field>
                        <Field
                          label="Normal orientation"
                          hint="How sheet normals are signed: radial from the calibration centre (default) or from the prior's gradient."
                        >
                          <Select
                            aria-label="Normal orientation"
                            value={fieldOrientation}
                            onChange={(event) => setFieldOrientation(event.target.value)}
                          >
                            <option value="">default · radial</option>
                            <option value="radial">radial</option>
                            <option value="prior-gradient">prior-gradient</option>
                          </Select>
                        </Field>
                      </>
                    ) : null}
                    {supportsCoarse ? (
                      <Field
                        label="Coarse correction"
                        hint="Two-level Schwarz: a global coarse solve at the start of each sweep, then the tiles. Fixed for the run; resume keeps it."
                      >
                        <Select
                          aria-label="Coarse correction"
                          value={coarseFactor}
                          onChange={(event) => setCoarseFactor(event.target.value)}
                        >
                          <option value="0">Off · one-level sweeps</option>
                          <option value="8">Factor 8</option>
                          <option value="16">Factor 16</option>
                        </Select>
                      </Field>
                    ) : null}
                  </div>
                  <p className="text-xs text-muted-foreground">
                    Tolerance measures equation residual, not geometric error. Continue retains approximate results;
                    numerical breakdowns still fail.
                  </p>
                  {!solverReady ? (
                    <p role="alert" className="text-xs text-rose-300">
                      Use a positive finite tolerance and positive integer budgets.
                    </p>
                  ) : null}
                </CollapsibleContent>
              </Collapsible>
            </Step>
          ) : null}

          {showReview ? (
            <Step
              id="step-review"
              number={task === "demo" ? 2 : 5}
              title="Review and start"
              done={plan?.state === "READY"}
            >
              <p className="text-base leading-7 text-stone-100">
                {task === "demo" ? (
                  <>Run the offline demo on a synthetic CT.</>
                ) : (
                  <>
                    Build a field for <strong>{scanSummary || "the selected CT"}</strong>
                    {regionSummary ? <> · {lower(regionSummary)}</> : null} · {lower(observationsSummary)}
                    {usesPrepared ? null : <> · {spacingText}</>} · {sweeps} sweeps.
                  </>
                )}
              </p>
              <ol aria-label="Pipeline" className="flex flex-wrap gap-2 text-xs">
                {pipeline.map((item) => (
                  <li key={item} className="rounded-full border border-border px-3 py-1 text-stone-300">
                    {item}
                  </li>
                ))}
              </ol>

              <div className="max-w-xl">
                <Field label="Run name">
                  <Input value={runName} maxLength={200} onChange={(event) => setRunName(event.target.value)} />
                </Field>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <Button
                  variant={plan?.state === "READY" ? "subtle" : "primary"}
                  disabled={!canPreflight || createPlan.isPending}
                  onClick={() => createPlan.mutate()}
                >
                  {createPlan.isPending ? "Checking…" : "Run preflight"}
                </Button>
                {plan?.state === "READY" ? (
                  <form
                    onSubmit={(event) => {
                      event.preventDefault();
                      createRun.mutate();
                    }}
                  >
                    <Button
                      type="submit"
                      variant="primary"
                      disabled={createRun.isPending || !runName.trim() || !canPreflight}
                    >
                      {createRun.isPending ? "Starting…" : "Start run"}
                      <ArrowRight className="size-4" />
                    </Button>
                  </form>
                ) : null}
                {!canOperate ? <span className="text-xs text-stone-400">Requires operator role.</span> : null}
              </div>
              {canOperate && missing.length ? (
                <p className="text-xs text-stone-400">Before preflight: {missing.join("; ")}.</p>
              ) : null}
              {createPlan.error ? <ErrorNotice error={createPlan.error} /> : null}
              {createRun.error ? <ErrorNotice error={createRun.error} /> : null}

              {plan ? (
                <div className="space-y-3 rounded border border-white/[0.08] bg-black/20 p-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge tone={stateTone(plan.state)}>{plan.state}</Badge>
                    <span className="text-xs text-stone-400">Plan {plan.id.slice(0, 8)}…</span>
                  </div>
                  {plan.preflight.errors.length ? (
                    <ul className="space-y-1">
                      {plan.preflight.errors.map((issue, index) => (
                        <li
                          key={`${issue.code}-${index}`}
                          className="rounded border border-rose-400/20 bg-rose-400/5 px-2 py-1 text-xs"
                        >
                          <span className="font-mono text-[10px] text-rose-300">{issue.code}</span>{" "}
                          <span className="text-rose-100/80">{issue.message}</span>
                        </li>
                      ))}
                    </ul>
                  ) : null}
                  {plan.preflight.warnings.length ? (
                    <ul className="space-y-1">
                      {plan.preflight.warnings.map((issue, index) => (
                        <li
                          key={`${issue.code}-${index}`}
                          className="rounded border border-amber-400/20 bg-amber-400/5 px-2 py-1 text-xs text-amber-100/80"
                        >
                          <span className="font-mono text-[10px] text-amber-300">{issue.code}</span> {issue.message}
                        </li>
                      ))}
                    </ul>
                  ) : null}
                  {plan.state !== "READY" ? (
                    <p className="text-xs text-stone-400">
                      Fix the blocking errors and preflight again to start a run.
                    </p>
                  ) : null}
                  {plan.preview ? (
                    <details>
                      <summary className="cursor-pointer text-xs text-stone-400">Command</summary>
                      <p className="mt-2 font-mono text-[11px] text-stone-400">recipe {recipeId}</p>
                      <pre className="mt-2 max-h-40 overflow-auto rounded bg-black/30 p-2 font-mono text-[11px] text-teal-100/80">
                        {plan.preview.argv.map((item) => JSON.stringify(item)).join(" ")}
                      </pre>
                    </details>
                  ) : null}
                </div>
              ) : null}
            </Step>
          ) : null}
        </div>

        <div className="space-y-4 xl:sticky xl:top-[var(--scroll-offset-top)]">
          <nav aria-label="Steps" className="rounded-xl border border-border bg-card/60 p-4">
            <p className="mb-2 text-sm font-semibold">Steps</p>
            <ol className="space-y-1 text-sm">
              {steps.map((step, index) => (
                <li key={step.id}>
                  {step.shown ? (
                    <a
                      href={`#${step.id}`}
                      onClick={(event) => {
                        event.preventDefault();
                        document.getElementById(step.id)?.scrollIntoView({ behavior: "smooth", block: "start" });
                      }}
                      className="flex min-h-8 items-center gap-2 rounded px-2 py-1 text-stone-300 hover:bg-white/5"
                    >
                      {step.done ? (
                        <Check className="size-4 text-teal-300" aria-label="done" />
                      ) : (
                        <span className="w-4 text-center text-xs text-stone-400">{index + 1}</span>
                      )}
                      {step.title}
                    </a>
                  ) : (
                    <span className="flex min-h-8 items-center gap-2 px-2 py-1 text-text-subtle">
                      <span className="w-4 text-center text-xs">{index + 1}</span>
                      {step.title}
                    </span>
                  )}
                </li>
              ))}
            </ol>
          </nav>
          <ActiveRuns />
        </div>
      </div>
    </div>
  );
}
