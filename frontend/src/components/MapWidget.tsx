"use client";

import { useEffect, useRef, useState } from "react";
import type { StyleSpecification } from "maplibre-gl";
import type { MapData } from "@/lib/types";
import { LoadError } from "@/components/product/LoadError";
import { useI18n } from "@/hooks/useI18n";
import {
  OPENFREEMAP_STYLE,
  SHOW_PIN_THRESHOLD,
  DISTANCE_LINE_SOURCE_ID,
  DISTANCE_LINE_LAYER_ID,
  resolveMapThemeColors,
} from "@/components/product/mapStyles";

// CSS is imported globally in layout.tsx — MapLibre must not import it here
// because component-level CSS imports are unreliable in Next.js production builds.

// Module-level cache so repeated mounts (multiple map results in history) share
// one fetch instead of re-requesting the style JSON each time.
let cachedStyle: StyleSpecification | null = null;

// MapLibre v4.x throws when a numeric comparison operator receives null from a
// tile feature property. Wrap bare `["get", "prop"]` expressions inside ordered
// comparisons with `["coalesce", ["get", "prop"], 0]` so null falls through as 0.
const NUMERIC_CMP_OPS = new Set([">=", "<=", ">", "<"]);
function nullSafeFilter(expr: unknown): unknown {
  if (!Array.isArray(expr)) return expr;
  const [op, ...args] = expr;
  if (
    typeof op === "string" &&
    NUMERIC_CMP_OPS.has(op) &&
    Array.isArray(args[0]) &&
    args[0][0] === "get"
  ) {
    return [op, ["coalesce", args[0], 0], ...args.slice(1)];
  }
  return [op, ...args.map(nullSafeFilter)];
}

interface Props {
  data: MapData;
}

export function MapWidget({ data }: Props) {
  const { t } = useI18n();
  const containerRef = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!containerRef.current) return;

    let cancelled = false;
    let mapInstance: import("maplibre-gl").Map | null = null;

    (async () => {
      try {
        const maplibregl = await import("maplibre-gl");
        // MapLibre v6 can't locate its worker inside a bundle (`import.meta.url` is not
        // the worker's URL), so point it at the asset the bundler emits for this literal
        // `new URL(..., import.meta.url)` pattern. One-time, per the v6 Next.js guide.
        if (!maplibregl.getWorkerUrl()) {
          maplibregl.setWorkerUrl(
            new URL("maplibre-gl/dist/maplibre-gl-worker.mjs", import.meta.url).toString()
          );
        }

        if (cancelled || !containerRef.current) return;

        const center: [number, number] =
          data.type === "location" && data.lat != null && data.lon != null
            ? [data.lon, data.lat]
            : data.type === "distance" && data.midpoint
            ? [data.midpoint.lon, data.midpoint.lat]
            : data.locations && data.locations.length > 0
            ? [
                data.locations.reduce((s, l) => s + l.lon, 0) / data.locations.length,
                data.locations.reduce((s, l) => s + l.lat, 0) / data.locations.length,
              ]
            : [0, 0];

          // Resolve map marker/line colors from active CSS variables so map chrome
          // stays in sync with current profile + light/dark theme.
          const themeColors = resolveMapThemeColors();

        // Fetch and sanitize the style for MapLibre v4.x compatibility:
        // 1. Strip terrain / raster-dem sources (pre-existing guard).
        // 2. Wrap numeric comparison `get` expressions with `coalesce` so that
        //    features whose properties are null don't throw "Expected value to be
        //    of type number, but found null instead" in the tile-parsing worker.
        //    MapLibre v3.x silently coerced nulls; v4.x is strict.
        if (!cachedStyle) {
          const styleResp = await fetch(OPENFREEMAP_STYLE);
          if (!styleResp.ok) throw new Error(`Map style: HTTP ${styleResp.status}`);
          const styleJson = await styleResp.json();
          delete styleJson.terrain;
          if (styleJson.sources) {
            for (const key of Object.keys(styleJson.sources)) {
              if (styleJson.sources[key].type === "raster-dem") {
                delete styleJson.sources[key];
              }
            }
          }
          if (styleJson.layers) {
            styleJson.layers = styleJson.layers.map(
              (layer: { filter?: unknown }) =>
                layer.filter
                  ? { ...layer, filter: nullSafeFilter(layer.filter) }
                  : layer
            );
          }
          cachedStyle = styleJson as StyleSpecification;
        }

        // Check again — component may have unmounted during the style fetch.
        if (cancelled || !containerRef.current) return;

        mapInstance = new maplibregl.Map({
          container: containerRef.current,
          style: cachedStyle,
          center,
          zoom: data.zoom,
          scrollZoom: false,
          boxZoom: false,
          doubleClickZoom: false,
          dragRotate: false,
          touchZoomRotate: false,
          attributionControl: false,
        });

        // Attribution at bottom-right (compact) — keeps bottom-left clear for the distance badge.
        mapInstance.addControl(
          new maplibregl.AttributionControl({ compact: true }),
          "bottom-right"
        );

        // Provide a transparent 1×1 placeholder for any missing sprite image so
        // the tile pipeline never stalls. Triggered e.g. by "road_" when a road
        // feature has null ref_length (["concat","road_",["get","ref_length"]]).
        // MapLibre v6: `styleimagemissing` is notify-only; images are supplied
        // through the resolver, which runs before an image is treated as missing.
        mapInstance.setMissingStyleImageResolver((id) => {
          if (!mapInstance?.hasImage(id)) {
            mapInstance?.addImage(id, {
              width: 1,
              height: 1,
              data: new Uint8Array(4),
            });
          }
        });

        mapInstance.on("load", () => {
          if (cancelled || !mapInstance) return;

          if (
            data.type === "location" &&
            data.lat != null &&
            data.lon != null &&
            data.zoom > SHOW_PIN_THRESHOLD
          ) {
            new maplibregl.Marker({ color: themeColors.primary })
              .setLngLat([data.lon, data.lat])
              .setPopup(new maplibregl.Popup({ closeButton: false }).setText(data.label ?? ""))
              .addTo(mapInstance);
          }

          if (data.type === "distance" && data.locations && data.locations.length === 2) {
            const [a, b] = data.locations;

            new maplibregl.Marker({ color: themeColors.primary })
              .setLngLat([a.lon, a.lat])
              .setPopup(new maplibregl.Popup({ closeButton: false }).setText(a.label))
              .addTo(mapInstance);

            new maplibregl.Marker({ color: themeColors.secondary })
              .setLngLat([b.lon, b.lat])
              .setPopup(new maplibregl.Popup({ closeButton: false }).setText(b.label))
              .addTo(mapInstance);

            if (mapInstance.getLayer(DISTANCE_LINE_LAYER_ID)) {
              mapInstance.removeLayer(DISTANCE_LINE_LAYER_ID);
            }
            if (mapInstance.getSource(DISTANCE_LINE_SOURCE_ID)) {
              mapInstance.removeSource(DISTANCE_LINE_SOURCE_ID);
            }

            mapInstance.addSource(DISTANCE_LINE_SOURCE_ID, {
              type: "geojson",
              data: {
                type: "Feature",
                geometry: {
                  type: "LineString",
                  coordinates: [
                    [a.lon, a.lat],
                    [b.lon, b.lat],
                  ],
                },
                properties: {},
              },
            });
            mapInstance.addLayer({
              id: DISTANCE_LINE_LAYER_ID,
              type: "line",
              source: DISTANCE_LINE_SOURCE_ID,
              layout: { "line-join": "round", "line-cap": "round" },
              paint: {
                "line-color": themeColors.distanceLine,
                "line-width": 2,
                "line-dasharray": [4, 3],
              },
            });

            mapInstance.fitBounds(
              [
                [Math.min(a.lon, b.lon), Math.min(a.lat, b.lat)],
                [Math.max(a.lon, b.lon), Math.max(a.lat, b.lat)],
              ],
              { padding: 32, animate: false }
            );
          }

          if (data.type === "multi" && data.locations && data.locations.length > 0) {
            data.locations.forEach((loc, i) => {
              new maplibregl.Marker({ color: themeColors.multiMarkerColors[i % themeColors.multiMarkerColors.length] })
                .setLngLat([loc.lon, loc.lat])
                .setPopup(new maplibregl.Popup({ closeButton: false }).setText(loc.label))
                .addTo(mapInstance!);
            });

            const lons = data.locations.map((l) => l.lon);
            const lats = data.locations.map((l) => l.lat);
            mapInstance.fitBounds(
              [
                [Math.min(...lons), Math.min(...lats)],
                [Math.max(...lons), Math.max(...lats)],
              ],
              { padding: 32, animate: false }
            );
          }
        });
      } catch (error) {
        // Style fetch or MapLibre init failed.
        mapInstance?.remove();
        mapInstance = null;
        console.error("Map could not be shown:", error);
        if (!cancelled) setFailed(true);
      }
    })();

    return () => {
      cancelled = true;
      mapInstance?.remove();
    };
  }, [data, attempt]);

  return (
    <div
      className="relative w-full max-w-sm rounded-lg border border-border shadow-sm"
      style={{ height: "192px" }}
    >
      <div ref={containerRef} className="rounded-lg overflow-hidden" style={{ width: "100%", height: "100%" }} />

      {failed && (
        <div className="absolute inset-0 flex items-center justify-center p-4">
          <LoadError
            message={t("workspace.mapFailed")}
            onRetry={() => {
              setFailed(false);
              setAttempt((n) => n + 1);
            }}
          />
        </div>
      )}

      {data.type === "distance" && data.distance_km != null && (
        <div className="absolute bottom-6 left-2 rounded bg-foreground/60 px-2 py-0.5 text-xs font-medium text-background">
          {t("workspace.mapDistanceBadge", {
            km: data.distance_km,
            miles: data.distance_miles ?? "?",
          })}
        </div>
      )}

      <a
        href={data.osm_url}
        target="_blank"
        rel="noopener noreferrer"
        aria-label={t("workspace.openFullMap")}
        className="absolute top-1 right-1 rounded bg-foreground/60 px-2 py-0.5 text-xs font-medium text-background hover:bg-foreground/75"
      >
        {t("workspace.openFullMap")} ↗
      </a>
    </div>
  );
}
