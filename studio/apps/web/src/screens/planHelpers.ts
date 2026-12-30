import type { JsonSchema, Recipe } from "../api/types";

export const PREPARED_ARRAYS = ["target", "weights", "observed"];
export const SERVER_OWNED = new Set(["output", "run", "field_run"]);
// Refused by the API: they name files or programs the CLI would load.
export const FORBIDDEN = new Set(["_cli_config", "executable"]);
// Inputs that take an uploaded resource or a file inside a completed run's output.
export const RESOURCE_OR_RUN = new Set(["lasagna_input"]);
// String flags that name a file the CLI loads: only an uploaded resource, never a typed path.
export const RESOURCE_ONLY = new Set(["flatten_cli_config"]);
// Default file inside the producer's output, per producer operation.
export const REFERENCE_FILES: Record<string, string> = { "wf.scroll_counted_density": "counted.lasagna.json" };

export type FormValue = string | boolean;

/** Form values -> typed CLI parameters for the given schema entries; empty fields are left unset. */
export function coerceParameters(
  entries: Array<[string, JsonSchema]>,
  values: Record<string, FormValue | undefined>,
): Record<string, unknown> {
  const parameters: Record<string, unknown> = {};
  for (const [name, schema] of entries) {
    const raw = values[name];
    if (raw === undefined || raw === "") continue;
    if (schema.type === "boolean") parameters[name] = Boolean(raw);
    else if (schema.enum) {
      parameters[name] = schema.enum.find((item) => String(item) === String(raw)) ?? String(raw);
    } else if (schema.type === "integer") {
      const parsed = Number.parseInt(String(raw), 10);
      if (Number.isNaN(parsed)) throw new Error(`${name} must be an integer`);
      parameters[name] = parsed;
    } else if (schema.type === "number") {
      const parsed = Number(String(raw));
      if (Number.isNaN(parsed)) throw new Error(`${name} must be a number`);
      parameters[name] = parsed;
    } else if (schema.type === "object" || schema.type === "array") {
      try {
        parameters[name] = JSON.parse(String(raw));
      } catch {
        throw new Error(`${name} is not valid JSON`);
      }
    } else {
      parameters[name] = String(raw);
    }
  }
  return parameters;
}

export function initialValues(recipe: Pick<Recipe, "parameters" | "defaults">): Record<string, FormValue> {
  const values: Record<string, FormValue> = {};
  for (const [name, schema] of Object.entries(recipe.parameters.properties ?? {})) {
    if (SERVER_OWNED.has(name) || schema.readOnly) continue;
    const value = name in recipe.defaults ? recipe.defaults[name] : schema.default;
    if (value === undefined || value === null) continue;
    values[name] =
      typeof value === "boolean" ? value : typeof value === "object" ? JSON.stringify(value) : String(value);
  }
  return values;
}
