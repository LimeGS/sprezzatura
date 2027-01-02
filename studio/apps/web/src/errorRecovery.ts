import { ApiError } from "./api/client";
import { ERROR_CODE_SUMMARIES } from "./copy";

export interface ErrorRecoveryAction {
  kind: "reload";
  label: string;
}

export interface ErrorPresentation {
  code?: string;
  title: string;
  guidance?: string;
  technicalDetails?: string;
  recommendedAction?: ErrorRecoveryAction;
}

export function isEngineUnavailableError(error: unknown): boolean {
  return error instanceof ApiError && error.status === 503 && error.code === "ENGINE_UNAVAILABLE";
}

export function shouldRetryQuery(count: number, error: unknown): boolean {
  if (error instanceof ApiError && error.status < 500) return false;
  if (isEngineUnavailableError(error)) return false;
  return count < 2;
}

function formatTechnicalDetails(code?: string, message?: string, details?: unknown): string | undefined {
  const parts: string[] = [];
  if (code) parts.push(`Code: ${code}`);
  if (message) parts.push(message);
  if (details !== undefined && details !== null) {
    parts.push(typeof details === "string" ? details : JSON.stringify(details, null, 2));
  }
  return parts.length ? parts.join("\n\n") : undefined;
}

export function describeError(error: unknown): ErrorPresentation {
  const apiError = error instanceof ApiError ? error : null;
  const rawMessage = error instanceof Error ? error.message : String(error);

  if (apiError) {
    if (isEngineUnavailableError(apiError)) {
      return {
        code: apiError.code,
        ...ERROR_CODE_SUMMARIES.ENGINE_UNAVAILABLE,
        technicalDetails: formatTechnicalDetails(apiError.code, rawMessage, apiError.details),
      };
    }
    if (apiError.status === 401) {
      return {
        code: apiError.code,
        title: "Sign-in required",
        guidance: "Your session may have expired. Reload the page to sign in again.",
        technicalDetails: formatTechnicalDetails(apiError.code, rawMessage, apiError.details),
        recommendedAction: {
          kind: "reload",
          label: "Reload page",
        },
      };
    }
    if (apiError.status === 403) {
      return {
        code: apiError.code,
        title: "Permission required",
        guidance: "Your current project role does not have permission for this action.",
        technicalDetails: formatTechnicalDetails(apiError.code, rawMessage, apiError.details),
      };
    }
    if (apiError.status === 502 || apiError.status === 503 || apiError.status === 504) {
      return {
        code: apiError.code,
        title: "Studio service is temporarily unavailable",
        guidance: "The server could not complete this request right now. Wait a moment and retry.",
        technicalDetails: formatTechnicalDetails(apiError.code, rawMessage, apiError.details),
      };
    }
    const mapped = apiError.code ? ERROR_CODE_SUMMARIES[apiError.code] : undefined;
    if (mapped) {
      return {
        code: apiError.code,
        title: mapped.title,
        guidance: mapped.guidance,
        technicalDetails: formatTechnicalDetails(apiError.code, rawMessage, apiError.details),
      };
    }
    return {
      code: apiError.code,
      title: rawMessage || `Request failed (${apiError.status})`,
      technicalDetails: formatTechnicalDetails(apiError.code, rawMessage || undefined, apiError.details),
    };
  }

  if (/graphics context lost|webgl/i.test(rawMessage)) {
    return {
      title: "3D viewer graphics context reset",
      guidance:
        "Your browser reset the GPU graphics context for the 3D canvas. Reload the viewer to restore it while keeping your selected run and mesh.",
      technicalDetails: rawMessage,
    };
  }

  if (error instanceof TypeError && /fetch|network/i.test(rawMessage)) {
    return {
      title: "Could not reach Studio",
      guidance: "Check your network connection and verify that the Studio server is running, then retry.",
      technicalDetails: rawMessage,
    };
  }

  return {
    title: rawMessage || "Unexpected error",
  };
}
