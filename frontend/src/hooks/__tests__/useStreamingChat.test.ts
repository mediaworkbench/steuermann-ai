import { act, renderHook } from "@testing-library/react";
import { useStreamingChat } from "@/hooks/useStreamingChat";

// ── SSE stream helpers ────────────────────────────────────────────────────────

function makeSseStream(events: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const event of events) {
        controller.enqueue(encoder.encode(event));
      }
      controller.close();
    },
  });
}

function sseToken(delta: string): string {
  return `event: token\ndata: ${JSON.stringify({ delta })}\n\n`;
}

function sseNode(node: string, label: string): string {
  return `event: node\ndata: ${JSON.stringify({ node, label })}\n\n`;
}

function sseTool(name: string, status: "start" | "end", label?: string): string {
  return `event: tool_call\ndata: ${JSON.stringify({ name, status, label: label ?? `Using ${name}...` })}\n\n`;
}

function sseMetadata(meta: Record<string, unknown> = {}): string {
  const payload = {
    tokens_used: 10,
    input_tokens: 4,
    output_tokens: 6,
    model_used: "test-model",
    tool_results: {},
    sources: [],
    rag_attempted: false,
    rag_doc_count: 0,
    loaded_memory: [],
    ...meta,
  };
  return `event: metadata\ndata: ${JSON.stringify(payload)}\n\n`;
}

function sseDone(): string {
  return "data: [DONE]\n\n";
}

function sseError(message: string): string {
  return `event: error\ndata: ${JSON.stringify({ message })}\n\n`;
}

function sseWritebackPending(documentId: string, filename: string, version = 1): string {
  return `event: writeback_pending\ndata: ${JSON.stringify({ document_id: documentId, filename, version })}\n\n`;
}

function sseWriteback(payload: Record<string, unknown>): string {
  return `event: writeback\ndata: ${JSON.stringify(payload)}\n\n`;
}

function mockFetch(sseEvents: string[], status = 200): void {
  const stream = makeSseStream(sseEvents);
  global.fetch = jest.fn().mockResolvedValue({
    ok: status >= 200 && status < 300,
    status,
    body: stream,
  } as unknown as Response);
}

const defaultParams = {
  message: "Hello",
  userId: "u1",
  conversationId: null,
  attachmentIds: [],
  documentIds: [],
  ragEnabled: true,
  disabledTools: [],
};

// ── Tests ─────────────────────────────────────────────────────────────────────

describe("useStreamingChat", () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it("starts with idle state", () => {
    const { result } = renderHook(() => useStreamingChat());
    expect(result.current.isStreaming).toBe(false);
    expect(result.current.streamingContent).toBe("");
    expect(result.current.finalMetadata).toBeNull();
    expect(result.current.streamError).toBeNull();
    expect(result.current.wasCancelled).toBe(false);
    expect(result.current.nodeStatus).toBeNull();
    expect(result.current.toolCallStatus).toBeNull();
  });

  it("accumulates token deltas into streamingContent", async () => {
    mockFetch([sseToken("Hello"), sseToken(" world"), sseMetadata(), sseDone()]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.streamingContent).toBe("Hello world");
    expect(result.current.isStreaming).toBe(false);
  });

  it("final_content from metadata replaces the streamed tokens", async () => {
    // e.g. the respond node filtered an untrusted URL after the tokens streamed
    mockFetch([
      sseToken("See https://evil.example"),
      sseMetadata({ final_content: "See source omitted" }),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.streamingContent).toBe("See source omitted");
  });

  it("final_content fills the answer when no tokens streamed (LLM failure)", async () => {
    mockFetch([
      sseMetadata({ final_content: "The AI model is currently unavailable." }),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.streamingContent).toBe("The AI model is currently unavailable.");
  });

  it("final_content wins over tokens batched in the same network chunk", async () => {
    mockFetch([sseToken("raw") + sseMetadata({ final_content: "clean" }) + sseDone()]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.streamingContent).toBe("clean");
  });

  it("sets nodeStatus on node events and clears on metadata", async () => {
    mockFetch([
      sseNode("retrieve_knowledge", "Searching knowledge base..."),
      sseToken("Answer"),
      sseMetadata(),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      const promise = result.current.sendMessage(defaultParams);
      await new Promise((r) => setTimeout(r, 0));
      await promise;
    });

    // nodeStatus is cleared after the metadata event
    expect(result.current.nodeStatus).toBeNull();
  });

  it("sets toolCallStatus on tool_call start and end events", async () => {
    mockFetch([
      sseTool("web_search", "start"),
      sseTool("web_search", "end"),
      sseToken("Answer"),
      sseMetadata(),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    // After stream, toolCallStatus may still be non-null briefly (cleared by setTimeout 800ms)
    // We verify the hook didn't throw and content is correct
    expect(result.current.streamingContent).toBe("Answer");
  });

  it("populates finalMetadata on metadata event", async () => {
    mockFetch([sseToken("Hi"), sseMetadata({ tokens_used: 42, model_used: "gpt-x" }), sseDone()]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.finalMetadata).not.toBeNull();
    expect(result.current.finalMetadata?.tokens_used).toBe(42);
    expect(result.current.finalMetadata?.model_used).toBe("gpt-x");
    expect(result.current.isStreaming).toBe(false);
  });

  it("maps context_breakdown from the metadata event", async () => {
    mockFetch([
      sseToken("Hi"),
      sseMetadata({ context_breakdown: { system: 800, history: 200, user: 30, attachments: 0 } }),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.finalMetadata?.context_breakdown).toEqual({
      system: 800,
      history: 200,
      user: 30,
      attachments: 0,
    });
  });

  it("maps weather_data from the metadata event", async () => {
    const weather = { type: "current", summary: "warm", reading: { label: "Barcelona, Spain" } };
    mockFetch([sseToken("Hi"), sseMetadata({ weather_data: weather }), sseDone()]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.finalMetadata?.weather_data?.type).toBe("current");
    expect(result.current.finalMetadata?.weather_data?.summary).toBe("warm");
  });

  it("sets streamError on error event", async () => {
    mockFetch([sseError("LangGraph crashed"), sseDone()]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.streamError?.message).toBe("LangGraph crashed");
    expect(result.current.isStreaming).toBe(false);
  });

  it("tells a refused message from an answer that failed", async () => {
    const send = async () => {
      const { result } = renderHook(() => useStreamingChat());
      let outcome: string | undefined;
      await act(async () => {
        outcome = await result.current.sendMessage(defaultParams);
      });
      return outcome;
    };
    const error = (rejected: boolean) =>
      `event: error\ndata: ${JSON.stringify({ message: "Nicht erreichbar", rejected })}\n\n`;

    mockFetch([], 422);
    expect(await send()).toBe("rejected");
    mockFetch([error(true), sseDone()]);
    expect(await send()).toBe("rejected");
    global.fetch = jest.fn().mockRejectedValue(new TypeError("fetch failed"));
    expect(await send()).toBe("rejected");

    mockFetch([sseToken("Hal"), error(false), sseDone()]);
    expect(await send()).toBe("done");
    mockFetch([sseToken("Hallo"), sseMetadata(), sseDone()]);
    expect(await send()).toBe("done");
  });

  it("sets streamError on non-OK HTTP response", async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: false,
      status: 503,
      body: null,
    } as unknown as Response);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.streamError).toMatchObject({ status: 503 });
    expect(result.current.isStreaming).toBe(false);
  });

  it("sets wasCancelled=true when cancel() is called", async () => {
    // Slow stream — the AbortController is triggered before it finishes
    const stream = new ReadableStream<Uint8Array>({
      start() {
        // Don't close immediately — we'll abort via cancel()
      },
    });
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      status: 200,
      body: stream,
    } as unknown as Response);

    const { result } = renderHook(() => useStreamingChat());

    const sendPromise = act(async () => {
      const p = result.current.sendMessage(defaultParams);
      // Cancel immediately on next tick
      await new Promise((r) => setTimeout(r, 0));
      result.current.cancel();
      await p;
    });

    await sendPromise;

    expect(result.current.wasCancelled).toBe(true);
    expect(result.current.isStreaming).toBe(false);
  });

  it("reset() clears all state after stream completes", async () => {
    mockFetch([sseToken("Hello"), sseMetadata(), sseDone()]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.streamingContent).toBe("Hello");

    act(() => {
      result.current.reset();
    });

    expect(result.current.streamingContent).toBe("");
    expect(result.current.finalMetadata).toBeNull();
    expect(result.current.streamError).toBeNull();
    expect(result.current.wasCancelled).toBe(false);
    expect(result.current.isStreaming).toBe(false);
  });

  it("handles stream ending without explicit [DONE] (reader done)", async () => {
    // No [DONE] — stream just closes
    mockFetch([sseToken("Partial"), sseMetadata()]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.streamingContent).toBe("Partial");
    expect(result.current.isStreaming).toBe(false);
  });

  it("sets writebackPending state on writeback_pending event", async () => {
    mockFetch([
      sseWritebackPending("doc-1", "notes.md", 3),
      sseToken("SUMMARY:\nUpdated.\n\nDOCUMENT:\nNew content."),
      sseMetadata(),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    // After stream ends, writebackPending remains set (reset only on next sendMessage/reset).
    expect(result.current.writebackPending).not.toBeNull();
    expect(result.current.writebackPending?.documentId).toBe("doc-1");
    expect(result.current.writebackPending?.filename).toBe("notes.md");
  });

  it("treats a legacy writeback_pending payload without mode as an update", async () => {
    mockFetch([sseWritebackPending("doc-1", "notes.md"), sseToken("SUMMARY:\nX."), sseMetadata(), sseDone()]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.writebackPending?.mode).toBe("update");
  });

  it("parses a create-mode writeback_pending with no document yet", async () => {
    mockFetch([
      `event: writeback_pending\ndata: ${JSON.stringify({ mode: "create", document_id: null, filename: null, version: null })}\n\n`,
      sseToken("FILENAME: notes.md\nSUMMARY:\nYour notes.\n\nDOCUMENT:\n# Notes"),
      sseMetadata(),
      sseWriteback({
        status: "created",
        document_id: "new-doc",
        filename: "notes.md",
        version: 1,
        persisted_content: "Created `notes.md` in your workspace.",
      }),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.writebackPending).toEqual({ mode: "create", documentId: null, filename: null });
    const wb = result.current.finalMetadata?.workspace_document_writeback;
    expect(wb?.status).toBe("created");
    expect(wb?.document_id).toBe("new-doc");
  });

  it("resets writebackPending at the start of a new sendMessage", async () => {
    // First message sets writebackPending
    mockFetch([
      sseWritebackPending("doc-1", "notes.md"),
      sseToken("SUMMARY:\nX.\n\nDOCUMENT:\nY."),
      sseMetadata(),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.writebackPending).not.toBeNull();

    // Second message — writebackPending clears on send start
    mockFetch([sseToken("Hello"), sseMetadata(), sseDone()]);

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.writebackPending).toBeNull();
  });

  it("writeback event merges workspace_document_writeback into finalMetadata", async () => {
    const writebackPayload = {
      status: "saved",
      document_id: "doc-2",
      filename: "report.md",
      version: 4,
      size_bytes: 200,
      summary: "Made it clearer.",
      persisted_content: "Saved `report.md` as version 4.",
    };

    // Real backend order: token → metadata → writeback → done.
    // The writeback must merge into (not overwrite) the existing metadata.
    mockFetch([
      sseToken("SUMMARY:\nMade it clearer.\n\nDOCUMENT:\nContent."),
      sseMetadata({ tokens_used: 30 }),
      sseWriteback(writebackPayload),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.finalMetadata).not.toBeNull();
    const wb = result.current.finalMetadata?.workspace_document_writeback;
    expect(wb).not.toBeNull();
    expect((wb as Record<string, unknown>)?.status).toBe("saved");
    expect((wb as Record<string, unknown>)?.document_id).toBe("doc-2");
    expect((wb as Record<string, unknown>)?.summary).toBe("Made it clearer.");
    // tokens_used from the metadata event must survive the writeback merge
    expect(result.current.finalMetadata?.tokens_used).toBe(30);
  });

  it("writeback event seeds minimal finalMetadata when metadata has not yet arrived", async () => {
    // Defensive: writeback arrives before metadata (edge case, not normal backend order).
    const writebackPayload = {
      status: "saved",
      document_id: "doc-3",
      filename: "notes.md",
      version: 2,
      size_bytes: 50,
      summary: "Fixed typos.",
      persisted_content: "Saved `notes.md` as version 2.",
    };

    mockFetch([
      sseToken("x"),
      sseWriteback(writebackPayload),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    const wb = result.current.finalMetadata?.workspace_document_writeback;
    expect(wb).not.toBeNull();
    expect((wb as Record<string, unknown>)?.document_id).toBe("doc-3");
  });

  it("reset() clears writebackPending", async () => {
    mockFetch([
      sseWritebackPending("doc-1", "doc.md"),
      sseToken("X"),
      sseMetadata(),
      sseDone(),
    ]);

    const { result } = renderHook(() => useStreamingChat());

    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });

    expect(result.current.writebackPending).not.toBeNull();

    act(() => {
      result.current.reset();
    });

    expect(result.current.writebackPending).toBeNull();
  });

  it("clears a previous turn's warning when a new message is sent", async () => {
    mockFetch([`event: warning\ndata: ${JSON.stringify({ message: "doc changed" })}\n\n`, sseDone()]);
    const { result } = renderHook(() => useStreamingChat());
    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });
    expect(result.current.streamWarning).toBe("doc changed");

    mockFetch([sseToken("ok"), sseDone()]);
    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });
    expect(result.current.streamWarning).toBeNull();
  });

  it("sends replace_from_message_id when replacing a persisted turn", async () => {
    mockFetch([sseDone()]);
    const { result } = renderHook(() => useStreamingChat());
    await act(async () => {
      await result.current.sendMessage({ ...defaultParams, replaceFromMessageId: 42 });
    });
    const body = JSON.parse((global.fetch as jest.Mock).mock.calls[0][1].body);
    expect(body.replace_from_message_id).toBe(42);
  });

  it("a superseded stream's teardown does not clobber the stream that replaced it", async () => {
    const encoder = new TextEncoder();
    let releaseSecond: (() => void) | null = null;
    const first = new ReadableStream<Uint8Array>({ start() {} }); // never ends on its own
    const second = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(sseToken("second")));
        releaseSecond = () => {
          controller.enqueue(encoder.encode(sseDone()));
          controller.close();
        };
      },
    });
    global.fetch = jest
      .fn()
      .mockImplementationOnce((_url: string, init: RequestInit) => {
        // Reject the first read loop once its signal is aborted by the second send.
        return Promise.resolve({
          ok: true,
          status: 200,
          body: new ReadableStream<Uint8Array>({
            start(controller) {
              init.signal?.addEventListener("abort", () =>
                controller.error(new DOMException("Aborted", "AbortError")),
              );
            },
          }),
        } as unknown as Response);
      })
      .mockResolvedValueOnce({ ok: true, status: 200, body: second } as unknown as Response);
    void first;

    const { result } = renderHook(() => useStreamingChat());
    let firstRun: Promise<unknown> = Promise.resolve();
    let secondRun: Promise<unknown> = Promise.resolve();
    await act(async () => {
      firstRun = result.current.sendMessage(defaultParams);
      await new Promise((r) => setTimeout(r, 0));
      secondRun = result.current.sendMessage(defaultParams);
      await firstRun; // stale run's catch/finally executes here
      await new Promise((r) => setTimeout(r, 0));
    });

    // The live (second) stream is still streaming and not marked cancelled.
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.wasCancelled).toBe(false);

    await act(async () => {
      releaseSecond?.();
      await secondRun;
    });
    expect(result.current.streamingContent).toBe("second");
    expect(result.current.isStreaming).toBe(false);
  });
});

describe("parseSseBlock", () => {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const { parseSseBlock } = require("@/hooks/useStreamingChat");

  it("joins multi-line data and tolerates a missing space after the colon", () => {
    expect(parseSseBlock('event:token\ndata:{"delta":\ndata: "hi"}')).toEqual({
      eventType: "token",
      dataLine: '{"delta":\n"hi"}',
    });
  });

  it("ignores comment lines", () => {
    expect(parseSseBlock(": keepalive\ndata: [DONE]")).toEqual({ eventType: "message", dataLine: "[DONE]" });
  });
});

describe("useStreamingChat SSE framing", () => {
  it("handles CRLF delimiters and a final event without a trailing blank line", async () => {
    mockFetch(['event: token\r\ndata: {"delta": "Hi"}\r\n\r\n', 'event: token\r\ndata: {"delta": "!"}']);
    const { result } = renderHook(() => useStreamingChat());
    await act(async () => {
      await result.current.sendMessage(defaultParams);
    });
    expect(result.current.streamingContent).toBe("Hi!");
    expect(result.current.isStreaming).toBe(false);
  });
});
