import { formatFileSize } from "@/components/workspace/utils";

type Translate = (key: string, vars?: Record<string, string | number>) => string;

/** A request the server answered with an error status. */
export class RequestError extends Error {
  constructor(
    readonly status: number,
    /** What the server said, for logs and admins; users see `describeError`. */
    readonly detail: string | null = null,
    /** Reason the UI has a text for (`requestErrors.<code>`), with its values. */
    readonly code: string | null = null,
    readonly params: Record<string, unknown> = {},
  ) {
    super(detail ?? `HTTP ${status}`);
    this.name = "RequestError";
  }
}

/** An error text the server already wrote in the user's language. */
export class ServerMessageError extends Error {}

/** Reads the reason out of an error response (`backend/errors.py`). */
export async function responseError(response: Response): Promise<RequestError> {
  const payload = (await Promise.resolve()
    .then(() => response.json())
    .catch(() => null)) as { detail?: unknown } | null;
  const detail = payload?.detail;
  if (typeof detail === "string") return new RequestError(response.status, detail);
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    const { code, message, ...params } = detail as Record<string, unknown>;
    return new RequestError(
      response.status,
      typeof message === "string" ? message : null,
      typeof code === "string" ? code : null,
      params,
    );
  }
  return new RequestError(response.status);
}

const STATUS_KEYS: Record<number, string> = {
  403: "notAllowed",
  404: "notFound",
  409: "conflict",
  410: "notFound",
  429: "tooManyRequests",
};

function textValues(params: Record<string, unknown>): Record<string, string | number> {
  const values: Record<string, string | number> = {};
  for (const [name, value] of Object.entries(params)) {
    if (name === "max_bytes" && typeof value === "number") values[name] = formatFileSize(value);
    else if (Array.isArray(value)) values[name] = value.join(", ");
    else if (typeof value === "string" || typeof value === "number") values[name] = value;
  }
  return values;
}

/** Why something failed, in the user's language. */
export function describeError(error: unknown, t: Translate, options: { withDetail?: boolean } = {}): string {
  if (error instanceof ServerMessageError) return error.message;
  // fetch() rejects with a TypeError when there is no connection.
  if (error instanceof TypeError) return t("requestErrors.noConnection");
  if (!(error instanceof RequestError)) return t("requestErrors.unexpected");
  if (error.code) {
    const key = `requestErrors.${error.code}`;
    const text = t(key, textValues(error.params));
    if (text !== key) return text;
  }
  const key = STATUS_KEYS[error.status] ?? (error.status >= 500 ? "serverProblem" : "unexpected");
  const text = t(`requestErrors.${key}`);
  return options.withDetail && error.detail ? `${text} (${error.detail})` : text;
}
