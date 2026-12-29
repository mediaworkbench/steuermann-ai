# Tool Catalog

This page is the user-facing reference for every tool built into Steuermann. For instructions on building your own tools, see [tool_development_guide.md](tool_development_guide.md).

---

## How Tools Are Loaded

Tools are registered in `config/profiles/<profile_id>/tools.yaml` and loaded at graph startup via the tool registry. Which tools are active for a given request is determined by a three-tier selection process:

1. **Layer 1 — Semantic prefilter:** Each query is embedded and scored via cosine similarity against tool descriptions. Intent boosts (+0.2) raise the score for tools that match recognized patterns (see the table below). Only tools above `similarity_threshold: 0.55` and passing the spread gate pass through.
2. **Layer 2 — LLM-driven selection:** The language model receives the candidate tools and decides which to call, in `native`, `structured`, or `react` mode depending on the model's capabilities.
3. **Layer 3 — Validation:** Tool name and arguments are validated against schema. Failed calls are retried up to 2 times with error feedback.

Which tools each user may use is controlled by role — see [Controlling Tool Access](#controlling-tool-access).

For the full selection architecture, see [tool_development_guide.md](tool_development_guide.md) § Tool Selection Architecture.

---

## Quick Reference

| Tool | Category | Vision LLM required | Intent boost |
| --- | --- | --- | --- |
| `calculator_tool` | Utility | No | Yes — math expressions, `berechne`, `calculate`, `sqrt(...)`; always offered for unit conversions ("150 Pfund in kg") |
| `datetime_tool` | Utility | No | Yes — date/time patterns, `heute`, `time`, `date` |
| `map_tool` | Utility | No | Yes — "where is", "map of", "how far", "distance between", "locate" |
| `weather_tool` | Utility | No | Yes — "weather", "wetter", "temperature", "forecast", "how warm", "warmer than" |
| `web_search_mcp` | Network | No | Yes — "search the web", "search online", "look up", "im Internet", "suche online" |
| `extract_webpage_mcp` | Network (MCP) | No | Yes — any URL in the message |
| `analyze_image_tool` | Vision | **Yes** | Yes — image URL (`.jpg/.png/.gif/.webp`) in message or image attachment in state |
| `ocr_tool` | Vision | **Yes** | Yes — "read text", "OCR", "Text erkennen" |
| `analyze_document_tool` | Vision | **Yes** | Yes — "scan invoice", "Rechnung scannen", "analyse document" |
| `analyze_chart_tool` | Vision | **Yes** | Yes — "analyze chart", "Diagramm", "chart" |
| `image_metadata_tool` | Image Library | No | No |
| `read_barcodes_tool` | Image Library | No | Yes — "scan barcode", "QR-Code", "barcode" |
| `csv_analyze_tool` | Spreadsheet | No | Yes — "sum/total/average/count/group by/filter" on a CSV or JSON workspace doc |

---

## Utility Tools

These tools are always available regardless of the active LLM model and require no external services.

### `calculator_tool`

Evaluates arithmetic and mathematical expressions.

**Capabilities:**

- Basic arithmetic, exponentiation, and parenthesized expressions
- Percentage calculations (`15% of 200`)
- Trigonometric functions (`sin`, `cos`, `tan`, `atan2`)
- Square root and logarithms (`sqrt(144)`, `log(1000)`)
- Unit conversions (kilometers to miles, Celsius to Fahrenheit, etc.)
- Statistical functions on lists (mean, median, standard deviation)
- Multilingual trigger recognition: German (`berechne`, `rechne`, `wie viel ist`), French (`calcule`, `combien`), English

**Returns:** Computed numeric result with optional unit label.

**Limits:** Results are capped at about 4,000 digits and factorials at 1000, so an expression can't block the service. Decimals need a point (`3.5`, not `3,5`).

**Intent boost triggers:** Numeric expressions with operators (`*`, `/`, `+`, `-`, `^`, `%`), `sqrt(`, `log(`, `calculate`, `berechne`, `calcule`.

**Configuration:** No profile-level config knobs. Enabled/disabled via `config/profiles/<id>/tools.yaml`.

---

### `datetime_tool`

Returns the current date and time, optionally in a specified timezone.

**Capabilities:**

- Current date and time in any IANA timezone (e.g. `Europe/Berlin`, `America/New_York`)
- Formatted output adapting to the user's language
- Date arithmetic (days until an event, days since a date)
- Day-of-week lookups

**Returns:** Formatted date/time string with timezone label.

**Intent boost triggers:** `today`, `heute`, `what time`, `what day`, `current date`, `now`, `jetzt`, `uhrzeit`, `datum`.

Questions about the current time ("what time is it", "wie spät ist es") always get this tool. The answering model is also told the local date and time, so follow-ups ("how many minutes until 6 pm?") work without it.

**Time zone:** without a place in the question, the profile's `timezone` in `config/profiles/<profile_id>/core.yaml` applies. To use another one, set `default_timezone` in the `config:` block of the tool's entry in `tools.yaml`.

---

### `map_tool`

Geocodes locations and measures straight-line distances using [Nominatim](https://nominatim.openstreetmap.org/) (OpenStreetMap) — free, no API key required. Results are displayed as an interactive map widget in the chat (MapLibre GL JS + [OpenFreeMap](https://openfreemap.org/) tiles, also free). Clicking the widget opens a full-resolution OpenStreetMap view in a new tab.

**Operations:**

| Operation | Description | Example trigger |
| --- | --- | --- |
| `locate` | Geocode a city, country, region, or continent; auto-zoom from bounding box | "Where is Berlin?", "Show me the map of Europe" |
| `distance` | Haversine straight-line distance between two places; two-pin map with dashed line | "How far is London from Madrid?" |
| `multi` | Multiple pins on one map with `fitBounds`; places that can't be found are named in the summary | "Show me Berlin, Paris, and Rome" |

**Auto-zoom logic:** Zoom level is derived from the Nominatim bounding box — city → 12, metro area → 10, country → 6, continent → 4. A marker pin is omitted for zoom ≤ 5 (continent and world views have no meaningful single point).

**Returns:** A JSON string with structured fields (`type`, `lat`, `lon`, `zoom`, `osm_url`, `summary`, and operation-specific extras). The `summary` field contains a human-readable sentence for the LLM; coordinates are consumed by the `MapWidget` frontend component.

**Intent boost triggers:** "where is", "where are", "map of", "show me the map", "how far", "distance from", "distance between", "locate", "wo ist", "wo liegt", "karte von", "wie weit", "entfernung".

**No configuration required** — Nominatim is a public endpoint (rate-limit: 1 req/s; acceptable for AI chat). No API keys, no Docker service.

---

### `weather_tool`

Fetches weather from [Open-Meteo](https://open-meteo.com/) — free, no API key required. It geocodes the place name with Open-Meteo's own geocoding endpoint, searched in English and German (so "Barcelona, Spain" / "Barcelona (Spain)" resolves to the right city), then queries the forecast API. Results are displayed as an interactive weather widget in the chat (`WeatherWidget`).

**Operations:**

| Operation | Description | Example trigger |
| --- | --- | --- |
| `current` | Current conditions for one place (temperature, feels-like, condition, humidity, wind) | "How is the weather in Barcelona, Spain?" |
| `compare` | Current temperature of two places plus the delta and which is warmer | "How much warmer is Barcelona than Schwerin?" |
| `forecast` | Daily forecast (min/max, condition, precipitation) for the next 7 days, each with its weekday | "Weather forecast for Berlin this week" |

**Returns:** A JSON string with structured fields (`type`, `summary`, and per-operation `reading`/`readings`/`days`). The `summary` field is a human-readable sentence the answering model narrates; the structured data feeds the `WeatherWidget`. Weather conditions use WMO weather codes mapped to a localized condition + icon in the widget.

**Intent boost triggers:** "weather", "wetter", "temperature", "temperatur", "forecast", "vorhersage", "how warm/cold", "wie warm/kalt", "warmer/colder", "wärmer/kälter", "how much warmer".

**Configuration keys** in `config/profiles/<profile_id>/tools.yaml` (the tool entry's `config:` block) — these map 1:1 to Open-Meteo query params and conversion happens server-side:

| Key | Default | Allowed values |
| --- | --- | --- |
| `temperature_unit` | `celsius` | `celsius`, `fahrenheit` |
| `wind_speed_unit` | `kmh` | `kmh`, `mph`, `ms`, `kn` |
| `precipitation_unit` | `mm` | `mm`, `inch` |

---

## Spreadsheet Tools

### `csv_analyze_tool`

Computes exact aggregates over workspace CSV/spreadsheet files and **JSON lists of records** using the Python stdlib — no pandas required. Operates over the **full file** on disk, bypassing the LLM context window limit (large files only reach the answering model as an excerpt).

**JSON files:** the records are a top-level array of objects, or the longest array-of-objects value of a top-level object (`{"data": [...], "meta": {...}}` → `data`). Each record is a row; nested objects become dotted columns (`address.city`). A JSON file without such an array returns `Error parsing JSON: …`.

**Operations:**

| Operation | Description | Example trigger |
| --- | --- | --- |
| `summary` | Row count, column names, inferred numeric vs text per column | "Describe this spreadsheet", "what columns are there?" |
| `aggregate` | `sum` / `mean` / `min` / `max` / `count` over a column; optional `group_by`, with `period` (`month` / `year`) for a date column. More than 40 groups: the 25 highest and 10 lowest. `min` / `max` name the row | "sum the amount column", "average price per category" |
| `filter` | Rows where `column <op> value`; ops: `== != > >= < <= contains`; compares numbers, text (case-insensitive) and dates (`YYYY-MM-DD`, `DD.MM.YYYY`). On a date column, `contains` with `2026-02`, `02.2026`, `-02-` or `02.` selects that month, whatever the date format of the file. `filter_column` / `filter_op` / `filter_value` also limit the rows of every other operation. `filters` takes several conditions (`[{"column", "op", "value"}, …]`): all must match, but several `==` values or months of the same column are alternatives | "filter where status == active", "sum of all amounts since 1 February" |
| `sort` | Rows ordered by a column (numbers, dates or text), highest first or `ascending` | "the 3 smallest orders", "sort by amount" |
| `head` / `tail` | First / last N rows (default 20) | "show the first 10 rows" |
| `unique` | Distinct values in a column | "unique values in the status column" |
| `value_counts` | Top-N value frequencies | "most common categories" |

**Delimiter detection:** `csv.Sniffer` automatically detects `,` `;` `\t` `|`  — handles German `;`-delimited exports. A file whose header has no delimiter is read as a single column.

**Numbers:** German (`1.234,56`) and English (`1,234.56`) formats, currencies before or after the number, percentages, spaced thousands and bracketed negatives. Whether `1.234` means 1234 or 1.234 is decided per column by its unambiguous values, then by the rest of the file, then by the delimiter (`;` → German). `aggregate` reports how many values were not numbers.

**Column names:** The tool-calling prompt lists each data file's columns with an example value, so the model passes real names instead of guessing them. An aggregation given as the operation (`count`, `sum`, …) works like `aggregate`.

**File access:** The tool receives the file's absolute `stored_path` via the tool-calling node's system prompt (native, structured and react mode). It validates the path is inside the workspace root (`CHAT_WORKSPACE_ROOT`) before reading — paths outside are rejected.

**Routing:** With a CSV or JSON workspace document in the turn the tool is always offered, past both routing gates; the model decides. A call with an unknown column or a text column to add up goes back to the model with the reason.

**Intent boost triggers (gated on a CSV or JSON workspace doc being present):** "sum", "total", "average", "mean", "count", "group by", "filter", "how many rows", "how many entries", "value counts", "head", "tail", "unique", "Summe", "Durchschnitt", "Mittelwert", "wie viele Zeilen", "Spalte auswerten", "CSV auswerten", "Tabelle auswerten", "gruppieren", "filtern", "highest", "lowest", "largest", "smallest", "how many", "höchste", "niedrigste", "größte", "kleinste", "gesamt", "wie viele".

**Returns:** Compact human-readable text (not JSON). Errors start with `"Error: …"`.

**No configuration required** — reads from the same workspace root as all other workspace documents.

---

## Network Tools

These tools communicate with external services over the Docker network.

### `web_search_mcp`

Searches the web through [SearXNG](https://docs.searxng.org/), a metasearch server that runs inside the Docker stack (`searxng:8080`, no published port). SearXNG asks several search engines at once, so a single engine that blocks or rate-limits requests doesn't stop the search. The search query is sent to those engines.

**Arguments:** `query`, `max_results` (1–25, default 10), `time_range` (`day`, `week`, `month`, `year`). SearXNG detects the language from the query.

**Returns:** JSON `{"query", "results": [{"title", "url", "snippet"}]}`. When nothing is found because the engines didn't answer, the result starts with `"Error: …"` and names them.

**Configuration keys** in the profile's `tools.yaml`:

| Key | Default | Description |
| --- | --- | --- |
| `server_url` | `$SEARXNG_URL` (`http://searxng:8080`) | SearXNG base URL |
| `timeout` | `15` | Request timeout in seconds |

**Search engines and safe search** are set in `docker/searxng/settings.yml` (then `docker compose restart searxng`). To use another SearXNG instance, set `SEARXNG_URL` in `.env`; that instance must allow the `json` format.

> **Note:** If search fails, check `docker compose logs searxng`. A `CAPTCHA` or `too many requests` entry means a search engine blocked your address for a while; the others keep answering.

### `extract_webpage_mcp`

Fetches one web page and returns its text. Runs as a Model Context Protocol (MCP) server inside the Docker stack (`duckduckgo-mcp:8000`), which refuses private and internal addresses.

**URL intent routing:** When the user's message contains a URL (other than an image), the tool is always offered to the model, past both routing gates; the model decides.

**Long pages:** up to 100,000 characters are fetched. A page over 12,000 characters is shortened to its beginning plus the passages closest to the question, with `[…]` for left-out parts and a note how much is shown.

**Configuration keys** in the profile's `tools.yaml`:

| Key | Default | Description |
| --- | --- | --- |
| `server_url` | `$WEB_FETCH_MCP_URL` (`http://duckduckgo-mcp:8000/mcp`) | MCP server endpoint |
| `default_tool` | `fetch_content` | Operation called on that server |

---

## Vision Tools

These four tools send images to the vision-capable LLM role. They all require `llm.roles.vision` to be configured in the active profile overlay. If `vision` is not present, the runtime falls back to the `chat` role — which may not support image input.

All vision tools share:

- Maximum image size: **10 MB**
- Attachment resolution: images referenced by path are loaded from `attachments_base_dir` (configurable per profile)
- Shared helpers in `universal_agentic_framework/tools/vision_utils.py` (base64 encoding, MIME detection, size validation)
- Pictures are prepared before they are sent: turned upright (EXIF), transparent parts filled, formats other than JPEG and PNG converted to PNG

### `analyze_image_tool`

General-purpose image understanding and description.

**Capabilities:**

- Describe image contents in natural language
- Answer specific questions about what is shown in an image
- Identify objects, scenes, text visible in the image, and layout

**Input:** Image URL (direct link or file path) or an image attachment already uploaded to the conversation.

**Returns:** Natural-language description or answer to the posed question.

**Intent boost triggers:** Image URL pattern in message (`.jpg`, `.jpeg`, `.png`, `.gif`, `.webp`), or image attachment present in conversation state.

---

### `ocr_tool`

Extracts text from images using the vision LLM.

**Capabilities:**

- Reads printed and handwritten text from photos, screenshots, and scans
- Preserves layout and line structure where possible
- Multilingual — recognizes any language visible in the image

**Returns:** Extracted text as a plain string, preserving line breaks.

**Intent boost triggers:** `ocr`, `read text`, `text erkennen`, `extract text`, `was steht`, `text aus bild`, `read the text in`.

---

### `analyze_document_tool`

Analyzes scanned documents, invoices, forms, and structured paperwork.

**Capabilities:**

- Extracts structured fields from invoices, receipts, and forms (vendor, date, line items, totals)
- Summarizes document content
- Identifies document type and key data points

**Returns:** Structured JSON with extracted fields, or a natural-language summary depending on the prompt.

**Intent boost triggers:** `scan invoice`, `Rechnung scannen`, `analyse document`, `document analysis`, `Dokument analysieren`, `receipt`, `form`.

---

### `analyze_chart_tool`

Interprets charts, graphs, and data visualizations.

**Capabilities:**

- Identifies chart type (bar, line, pie, scatter, etc.)
- Extracts data trends, peaks, and anomalies described in the chart
- Reads axis labels, legend entries, and titles

**Returns:** Natural-language analysis of the chart, including extracted values where readable.

**Intent boost triggers:** `analyze chart`, `Diagramm`, `chart analysis`, `graph`, `Diagramm analysieren`, `what does this chart show`.

---

## Image Library Tools

These tools process images using local libraries (Pillow, pyzbar) and do **not** send images to the LLM. They work regardless of the active LLM model configuration.

### `image_metadata_tool`

Extracts EXIF metadata and technical properties from image files using Pillow.

**Capabilities:**

- Image format, dimensions (width × height), color mode, and DPI
- Camera make and model (from EXIF if present)
- Capture date and time, exposure settings and lens
- GPS coordinates (decimal latitude/longitude) if embedded
- Embedded copyright and artist fields

**Returns:** Structured dictionary of metadata fields, omitting absent fields.

**Intent boost triggers:** "exif", "metadata", "Metadaten", "GPS", "when/where was this photo taken", "aufgenommen", "Aufnahmedatum", "Kamera".

---

### `read_barcodes_tool`

Decodes barcodes and QR codes from images using pyzbar.

**Capabilities:**

- QR codes, Code 128, Code 39, EAN-13, EAN-8, UPC-A, UPC-E, Data Matrix, and other formats supported by pyzbar
- Returns decoded data, barcode type, and bounding-box position
- Multiple barcodes in a single image are all decoded

**Returns:** List of decoded results: `{data, type, position}` per barcode found.

**Intent boost triggers:** `scan barcode`, `QR-Code`, `barcode`, `QR code`, `read barcode`, `decode`.

> **System dependency:** pyzbar requires `libzbar0` (Linux) or `zbar` (macOS). This is installed in the Docker image. If running tools directly on the host, install the system library before running tests that exercise this tool.

---

## Controlling Tool Access

A profile's `config/profiles/<profile_id>/tools.yaml` is the **catalog** — the complete set of tools loaded for that profile. There is no per-tool `enabled` flag; every listed tool is loaded. (To stop a tool from loading at all, remove its entry from `tools.yaml`.) Profile-specific `config` overrides are still applied per entry:

```yaml
# config/profiles/my-profile/tools.yaml
tools:
  - name: weather_tool
    path: universal_agentic_framework/tools/weather
    config:
      temperature_unit: fahrenheit   # profile-specific config override
```

**Who may use each tool is decided at runtime, not in config:**

1. **Per role (admin-controlled).** Administrators assign the allowed tools for each role (`user`, `researcher`) on the **Admin** page. The mapping is stored in the `role_tool_permissions` table and enforced **server-side** in the graph's `load_tools` node — a user can never invoke a tool their role isn't allowed, even if the UI is bypassed. Administrators always have access to every tool. A role with **no** stored row blocks all tools (fail-closed); on a fresh deployment `user` and `researcher` are seeded with the full catalog.
2. **Per user — saved preference (Settings).** Each user enables/disables their allowed tools in **Settings** (persisted as `tool_toggles`). This is the user's standing preference and controls **which tools appear in the chat composer's Tools menu** — a tool turned off in Settings is hidden from the menu. A toggle can never re-enable a tool the role disallows.
3. **Per user — per-chat quick toggle (composer).** The composer's **Tools** menu is a transient, per-conversation quick disable: clicking a tool turns it off for *that chat's* next inferences only (it stays listed, shown OFF, and can be re-enabled). This never changes the saved Settings preference. The disabled set is sent with each chat request (`disabled_tools`) and overlaid onto `tool_toggles` for that inference only.

On the Admin and Settings pages tools are grouped into three columns — **Text**, **Vision**, and **Auxiliary** — derived from each tool's manifest `category` field.

The profile's `tools.yaml` is the sole source of truth for the catalog — there is no base registry to inherit from.

---

## Related Documentation

- **[tool_development_guide.md](tool_development_guide.md)** — building custom tools, MCP integrations, tool manifest schema
- **[configuration.md](configuration.md)** — full configuration reference including `tools.yaml` schema
- **[deployment_guide.md](deployment_guide.md)** — Docker service topology (where `searxng` and `duckduckgo-mcp` run)
