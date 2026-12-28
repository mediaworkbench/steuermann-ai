import { RequestError, ServerMessageError, describeError, responseError } from "@/lib/requestErrors";
import { messageLength } from "@/lib/chatLimits";
import { testI18n } from "@/lib/testing/i18n";

const en = testI18n.en.t;
const de = testI18n.de.t;

function response(status: number, body?: unknown): Response {
  return {
    status,
    json: async () => {
      if (body === undefined) throw new SyntaxError("not json");
      return body;
    },
  } as Response;
}

test("a coded error is explained in the user's language, with its values", async () => {
  const error = await responseError(
    response(400, { detail: { code: "file_type_not_allowed", message: "…", allowed: [".txt", ".md"] } }),
  );
  expect(describeError(error, en)).toBe("This file type isn't supported here. Allowed: .txt, .md");
  expect(describeError(error, de)).toBe("Dieser Dateityp wird hier nicht unterstützt. Erlaubt: .txt, .md");
});

test("technical details are only shown on request", async () => {
  const error = await responseError(response(502, { detail: "Qdrant unreachable" }));
  expect(describeError(error, en)).toBe("The server has a problem right now. Please try again shortly.");
  expect(describeError(error, en, { withDetail: true })).toContain("(Qdrant unreachable)");
});

test("errors without a readable body are explained by their status", async () => {
  expect(describeError(await responseError(response(429, { error: "30 per 1 minute" })), en)).toContain("Too many requests");
  expect(describeError(await responseError(response(500)), en)).toContain("server has a problem");
  // FastAPI's validation errors are a list.
  expect(describeError(await responseError(response(422, { detail: [{ msg: "x" }] })), en)).toContain("went wrong");
  expect(describeError(new RequestError(400, "x", "new_code"), en)).toContain("went wrong");
});

test("connection problems and texts written by the server", () => {
  expect(describeError(new TypeError("Failed to fetch"), en)).toContain("No connection");
  expect(describeError(new ServerMessageError("Der Assistent ist gerade nicht erreichbar."), de)).toBe(
    "Der Assistent ist gerade nicht erreichbar.",
  );
});

test("message length is counted like on the server", () => {
  expect(messageLength("  ab👍 \n")).toBe(3);
});
