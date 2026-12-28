/** Fired on `window` when the backend answers 401, so the session can be re-checked. */
export const UNAUTHORIZED_EVENT = "steuermann:unauthorized";

/**
 * `fetch` for calls to our own API. A 401 usually means the session ended while the
 * page was open; `SessionProvider` listens for the event, asks the session endpoint
 * whether that is really the case, and only then goes to the login page.
 */
export async function apiFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const response = await fetch(input, init);
  if (response?.status === 401 && typeof window !== "undefined") {
    window.dispatchEvent(new Event(UNAUTHORIZED_EVENT));
  }
  return response;
}
