import {
  looksLikeWriteback,
  resolveCompactWriteback,
  splitWritebackStream,
  streamedFilename,
} from "@/lib/writeback";

describe("looksLikeWriteback", () => {
  it("returns true for SUMMARY: prefix", () => {
    expect(looksLikeWriteback("SUMMARY:\nImproved.")).toBe(true);
  });

  it("returns true with leading whitespace", () => {
    expect(looksLikeWriteback("  SUMMARY:\nImproved.")).toBe(true);
  });

  it("returns false for plain text", () => {
    expect(looksLikeWriteback("Hello world")).toBe(false);
  });

  it("returns true for a create-mode FILENAME: prefix", () => {
    expect(looksLikeWriteback("FILENAME: notes.md\nSUMMARY:\nX.")).toBe(true);
  });

  it("returns false for empty string", () => {
    expect(looksLikeWriteback("")).toBe(false);
  });

  it("is case-sensitive (lowercase 'summary:' is not a match)", () => {
    expect(looksLikeWriteback("summary:\nLowercase")).toBe(false);
  });
});

describe("splitWritebackStream", () => {
  it("returns empty summary when no SUMMARY: header present", () => {
    const result = splitWritebackStream("Hello world");
    expect(result.summary).toBe("");
    expect(result.inDocument).toBe(false);
  });

  it("returns empty for empty string", () => {
    const result = splitWritebackStream("");
    expect(result.summary).toBe("");
    expect(result.inDocument).toBe(false);
  });

  it("extracts summary before double-newline DOCUMENT: marker", () => {
    const result = splitWritebackStream("SUMMARY:\nImproved clarity.\n\nDOCUMENT:\nNew content here.");
    expect(result.summary).toBe("Improved clarity.");
    expect(result.inDocument).toBe(true);
  });

  it("extracts summary before single-newline DOCUMENT: marker (tolerant)", () => {
    const result = splitWritebackStream("SUMMARY:\nGood summary.\nDOCUMENT:\nContent");
    expect(result.summary).toBe("Good summary.");
    expect(result.inDocument).toBe(true);
  });

  it("handles multiple newlines before DOCUMENT:", () => {
    const result = splitWritebackStream("SUMMARY:\nMultiple newlines.\n\n\nDOCUMENT:\nContent");
    expect(result.summary).toBe("Multiple newlines.");
    expect(result.inDocument).toBe(true);
  });

  it("returns partial summary when DOCUMENT: not yet seen (streaming mid-flight)", () => {
    const result = splitWritebackStream("SUMMARY:\nImproved clar");
    expect(result.summary).toBe("Improved clar");
    expect(result.inDocument).toBe(false);
  });

  it("returns empty summary if SUMMARY: is present but no content yet", () => {
    const result = splitWritebackStream("SUMMARY:\n");
    expect(result.summary).toBe("");
    expect(result.inDocument).toBe(false);
  });

  it("does not leak DOCUMENT: body into summary", () => {
    const result = splitWritebackStream("SUMMARY:\nThe summary.\n\nDOCUMENT:\nLine one\nLine two");
    expect(result.summary).toBe("The summary.");
    expect(result.inDocument).toBe(true);
  });

  it("trims whitespace from the extracted summary", () => {
    const result = splitWritebackStream("SUMMARY:\n  Trimmed summary.  \n\nDOCUMENT:\nContent");
    expect(result.summary).toBe("Trimmed summary.");
  });
});

describe("splitWritebackStream with a FILENAME: header", () => {
  it("skips the FILENAME line and returns the summary", () => {
    const result = splitWritebackStream("FILENAME: notes.md\nSUMMARY:\nYour notes.\n\nDOCUMENT:\n# N");
    expect(result.summary).toBe("Your notes.");
    expect(result.inDocument).toBe(true);
  });
});

describe("streamedFilename", () => {
  it("returns the name once the FILENAME line is complete", () => {
    expect(streamedFilename("FILENAME: notes.md\nSUMMARY:")).toBe("notes.md");
    expect(streamedFilename("FILENAME: `notes.md`\n")).toBe("notes.md");
  });

  it("returns null while the line is still streaming or absent", () => {
    expect(streamedFilename("FILENAME: not")).toBeNull();
    expect(streamedFilename("SUMMARY:\nX")).toBeNull();
    expect(streamedFilename("")).toBeNull();
  });
});

describe("resolveCompactWriteback", () => {
  const base = { isStreaming: true, streamingContent: "", activeDocFilename: null };

  it("uses the pending event for an update", () => {
    expect(
      resolveCompactWriteback({ ...base, pending: { mode: "update", filename: "a.md" } }),
    ).toEqual({ mode: "update", filename: "a.md" });
  });

  it("names a new document from the streamed FILENAME line", () => {
    expect(
      resolveCompactWriteback({
        ...base,
        pending: { mode: "create", filename: null },
        streamingContent: "FILENAME: notes.md\nSUMMARY:\n",
        activeDocFilename: "other.md",
      }),
    ).toEqual({ mode: "create", filename: "notes.md" });
  });

  it("never labels a create with the open document's name", () => {
    expect(
      resolveCompactWriteback({
        ...base,
        pending: { mode: "create", filename: null },
        streamingContent: "SUMMARY:\n",
        activeDocFilename: "other.md",
      }),
    ).toEqual({ mode: "create", filename: null });
  });

  it("falls back to the open document when no pending event arrived", () => {
    expect(
      resolveCompactWriteback({
        ...base,
        pending: null,
        streamingContent: "SUMMARY:\nX",
        activeDocFilename: "open.md",
      }),
    ).toEqual({ mode: "update", filename: "open.md" });
  });

  it("returns null for an ordinary answer", () => {
    expect(
      resolveCompactWriteback({ ...base, pending: null, streamingContent: "Hello", activeDocFilename: "open.md" }),
    ).toBeNull();
  });
});
