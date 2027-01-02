import type { Resource } from "../api/types";
import type { NativeFlatteningMode } from "../screens/meshExtractorHelpers";
import { ErrorNotice, Field, Input, Select } from "../ui";

export interface FlatteningControlsProps {
  flattening: NativeFlatteningMode;
  onFlatteningChange: (value: NativeFlatteningMode) => void;
  pitchUm: string;
  onPitchUmChange: (value: string) => void;
  cudaAllowed: boolean;
  lockedFibreSlim?: boolean;
}

export function FlatteningControls({
  flattening,
  onFlatteningChange,
  pitchUm,
  onPitchUmChange,
  cudaAllowed,
  lockedFibreSlim = false,
}: FlatteningControlsProps) {
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      <Field label="Flattening algorithm">
        <Select
          aria-label="Flattening algorithm"
          value={lockedFibreSlim ? "fibre-slim" : flattening}
          onChange={(e) => onFlatteningChange(e.target.value as NativeFlatteningMode)}
        >
          {lockedFibreSlim ? (
            <option value="fibre-slim">C++ Fibre-aligned SLIM (extract-sheet)</option>
          ) : (
            <>
              <option value="slim">C++ CPU SLIM</option>
              <option value="lscm">C++ LSCM</option>
              <option value="fibre-slim">C++ Fibre-aligned SLIM</option>
              <option value="cuda-slim" disabled={!cudaAllowed}>
                C++ CUDA SLIM (FP64){!cudaAllowed ? " (unauthorized)" : ""}
              </option>
            </>
          )}
        </Select>
      </Field>
      <Field label="Pixel pitch (µm)">
        <Input
          aria-label="Pixel pitch"
          value={pitchUm}
          onChange={(e) => onPitchUmChange(e.target.value)}
          placeholder="19.2"
        />
      </Field>
    </div>
  );
}

export interface OptionalCtVolumeFieldProps {
  label: string;
  hint: string;
  ariaLabel?: string;
  emptyOptionLabel: string;
  value: string;
  onChange: (value: string) => void;
  assets: readonly Resource[];
  error?: unknown;
  onRetry?: () => void;
}

export function OptionalCtVolumeField({
  label,
  hint,
  ariaLabel = label,
  emptyOptionLabel,
  value,
  onChange,
  assets,
  error,
  onRetry,
}: OptionalCtVolumeFieldProps) {
  return (
    <>
      <Field label={label} hint={hint}>
        <Select aria-label={ariaLabel} value={value} onChange={(e) => onChange(e.target.value)}>
          <option value="">{emptyOptionLabel}</option>
          {assets.map((r) => (
            <option key={r.id} value={r.latest_revision_id!}>
              {r.name} · v{r.latest_revision_no}
            </option>
          ))}
        </Select>
      </Field>
      {error ? <ErrorNotice error={error} onRetry={onRetry} /> : null}
    </>
  );
}
