import React, { useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  Download,
  Globe,
  History,
  Image as ImageIcon,
  Layers,
  Plus,
  Radar,
  RefreshCw,
  Satellite,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";

const PRESET_QUERIES = [
  "building along the road",
  "vehicle in the parking area",
  "paved road",
  "Segment cultivated agricultural fields.",
  "Segment all rivers and water bodies.",
  "Highlight buildings surrounded by vegetation.",
  "Identify agricultural fields near water bodies.",
];

const SENSOR_OPTIONS = [
  { key: "optical", label: "Optical RGB" },
  { key: "multispectral", label: "Multispectral (S2)" },
  { key: "sar", label: "SAR (Sentinel-1)" },
  { key: "optical_sar", label: "Optical + SAR" },
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("multi_sensor");
  const [sensorMode, setSensorMode] = useState("optical");

  const [samples, setSamples] = useState([]);
  const [history, setHistory] = useState([]);

  const [uploaded, setUploaded] = useState(null);
  const [sarUploaded, setSarUploaded] = useState(null);
  const [sensorNote, setSensorNote] = useState("");
  const [queries, setQueries] = useState(["building along the road"]);
  const [newQuery, setNewQuery] = useState("");

  const [threshold, setThreshold] = useState(0.5);
  const [opacity, setOpacity] = useState(0.45);
  const [refineMask, setRefineMask] = useState(true);
  const [promptEnsemble, setPromptEnsemble] = useState(true);
  const [flipTta, setFlipTta] = useState(false);

  const [segResult, setSegResult] = useState(null);
  const [selectedIdx, setSelectedIdx] = useState(-1); // -1 = combined overlay
  const [viewMode, setViewMode] = useState("split"); // split | overlay | mask | confidence

  const [loadingUpload, setLoadingUpload] = useState(false);
  const [loadingSeg, setLoadingSeg] = useState(false);
  const [error, setError] = useState("");

  const fetchMeta = async () => {
    try {
      const [hRes, mRes, sRes, histRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/models"),
        fetch("/api/samples"),
        fetch("/api/history?limit=15"),
      ]);
      if (hRes.ok) {
        const hData = await hRes.json();
        setHealth(hData);
        if (hData.active_variant) setSelectedModel(hData.active_variant);
      }
      if (mRes.ok) setModels(await mRes.json());
      if (sRes.ok) setSamples(await sRes.json());
      if (histRes.ok) setHistory(await histRes.json());
    } catch {
      // Backend might still be starting
    }
  };

  useEffect(() => {
    fetchMeta();
  }, []);

  const currentModelInfo = models.find((m) => m.key === selectedModel) || null;

  const isSensorSupported = (modeKey) => {
    if (!currentModelInfo) return modeKey === "optical";
    if (!currentModelInfo.available) return false;
    if (modeKey === "multispectral") return currentModelInfo.supports_multispectral;
    if (modeKey === "sar" || modeKey === "optical_sar") return currentModelInfo.supports_sar;
    return true;
  };

  const handleModelChange = async (variant) => {
    setSelectedModel(variant);
    setError("");
    const info = models.find((m) => m.key === variant);
    if (info) {
      if ((sensorMode === "sar" || sensorMode === "optical_sar") && !info.supports_sar) {
        setSensorMode("optical");
      } else if (sensorMode === "multispectral" && !info.supports_multispectral) {
        setSensorMode("optical");
      }
    }
    try {
      const res = await fetch(`/api/select-model?variant=${encodeURIComponent(variant)}`, {
        method: "POST",
      });
      if (res.ok) {
        const hRes = await fetch("/api/health");
        if (hRes.ok) setHealth(await hRes.json());
      }
    } catch {
      // Non-fatal UI refresh
    }
  };

  const handleFileUpload = async (file, modality = "optical") => {
    if (!file) return;
    setError("");
    setLoadingUpload(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`/api/upload?modality=${encodeURIComponent(modality)}`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Upload failed");
      }
      const data = await res.json();
      if (modality === "sar") {
        setSarUploaded(data);
        if (!uploaded) setUploaded(data);
        if (isSensorSupported("optical_sar") && uploaded) {
          setSensorMode("optical_sar");
        } else if (isSensorSupported("sar")) {
          setSensorMode("sar");
        }
      } else {
        setUploaded(data);
        if (data.has_multispectral && isSensorSupported("multispectral")) {
          setSensorMode("multispectral");
        }
      }
      setSegResult(null);
      setSelectedIdx(-1);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoadingUpload(false);
    }
  };

  const handleLoadSample = async (sample) => {
    setError("");
    setLoadingUpload(true);
    try {
      const url = `/api/load-sample?sample_path=${encodeURIComponent(
        sample.path
      )}&sar_path=${encodeURIComponent(sample.sar_path || "")}`;
      const res = await fetch(url, { method: "POST" });
      if (!res.ok) throw new Error("Failed to load sample image");
      const data = await res.json();
      setUploaded(data);
      setSarUploaded(sample.sar_path ? { ...data, is_paired_sample: true } : null);
      if (sample.sensor === "optical_sar" && isSensorSupported("optical_sar")) {
        setSensorMode("optical_sar");
      } else if (data.has_multispectral && isSensorSupported("multispectral")) {
        setSensorMode("multispectral");
      } else {
        setSensorMode("optical");
      }
      setSegResult(null);
      setSelectedIdx(-1);
      if (sample.suggested_query) {
        setQueries([sample.suggested_query]);
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setLoadingUpload(false);
    }
  };

  const runSegmentation = async (overrideParams = {}) => {
    if (!uploaded) {
      setError("Please upload a satellite image or load a sample first.");
      return;
    }
    const cleanQueries = (overrideParams.queries || queries)
      .map((q) => q.trim())
      .filter(Boolean);
    if (cleanQueries.length === 0) {
      setError("Enter at least one natural-language query.");
      return;
    }

    setError("");
    setLoadingSeg(true);
    try {
      const res = await fetch("/api/segment", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_id: uploaded.image_id,
          queries: cleanQueries,
          model_variant: selectedModel,
          sensor_mode: sensorMode,
          sar_image_id: sarUploaded && !sarUploaded.is_paired_sample ? sarUploaded.image_id : null,
          sensor_metadata: sensorNote ? { notes: sensorNote } : null,
          threshold: overrideParams.threshold ?? threshold,
          opacity: overrideParams.opacity ?? opacity,
          refine_mask: overrideParams.refineMask ?? refineMask,
          prompt_ensemble: overrideParams.promptEnsemble ?? promptEnsemble,
          flip_tta: overrideParams.flipTta ?? flipTta,
        }),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Segmentation failed");
      }
      const data = await res.json();
      setSegResult(data);
      if (selectedIdx >= data.results.length) setSelectedIdx(-1);
      const histRes = await fetch("/api/history?limit=15");
      if (histRes.ok) setHistory(await histRes.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoadingSeg(false);
    }
  };

  const addQuery = (text) => {
    const q = (text ?? newQuery).trim();
    if (!q) return;
    if (!queries.includes(q)) {
      setQueries([...queries, q]);
    }
    if (text === undefined) setNewQuery("");
  };

  const removeQuery = (idx) => {
    setQueries(queries.filter((_, i) => i !== idx));
  };

  const activeResult =
    segResult && selectedIdx >= 0 ? segResult.results[selectedIdx] : null;

  const displayedOverlay = activeResult
    ? `data:image/png;base64,${activeResult.overlay_base64}`
    : segResult
    ? `data:image/png;base64,${segResult.combined_overlay_base64}`
    : null;

  const displayedMask = activeResult
    ? `data:image/png;base64,${activeResult.mask_base64}`
    : segResult && segResult.results[0]
    ? `data:image/png;base64,${segResult.results[0].mask_base64}`
    : null;

  const displayedConf = activeResult
    ? `data:image/png;base64,${activeResult.confidence_map_base64}`
    : segResult && segResult.results[0]
    ? `data:image/png;base64,${segResult.results[0].confidence_map_base64}`
    : null;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30">
              <Satellite className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">
                TextGeoSeg
              </h1>
              <p className="text-xs text-slate-400">
                Context-Aware Spatial-Spectral & Multi-Sensor Geospatial Segmentation
              </p>
            </div>
          </div>

          {health && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="rounded-full bg-slate-800 px-3 py-1 text-slate-300">
                Model: <strong className="text-emerald-400">{health.active_variant || selectedModel}</strong>
              </span>
              <span className="rounded-full bg-slate-800 px-3 py-1 text-slate-300">
                Fusion: <strong className="text-cyan-400">{health.fusion_strategy}</strong>
              </span>
              <span className="rounded-full bg-slate-800 px-3 py-1 text-slate-300">
                Sensor: <strong className="text-violet-300">{sensorMode}</strong>
              </span>
              <span
                className={`rounded-full px-3 py-1 ${
                  health.supports_sar
                    ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30"
                    : "bg-slate-800 text-slate-400"
                }`}
              >
                {health.supports_sar ? "Optical + SAR Ready" : "Optical Only"}
              </span>
            </div>
          )}
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-6 py-6 lg:grid-cols-12">
        {/* Left Sidebar: Model/Sensor, Upload, Queries, Controls */}
        <section className="space-y-5 lg:col-span-4">
          {/* Model & Sensor Selection */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-200">
              <Cpu className="h-4 w-4 text-cyan-400" />
              Architecture & Sensor Mode
            </h2>
            <label className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Model Checkpoint
            </label>
            <select
              value={selectedModel}
              onChange={(e) => handleModelChange(e.target.value)}
              className="mb-3 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            >
              {models.map((m) => (
                <option key={m.key} value={m.key} disabled={!m.available}>
                  {m.label} {!m.available ? "(Not Trained)" : ""}
                </option>
              ))}
            </select>

            <label className="mb-1.5 block text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Sensor Modality
            </label>
            <div className="grid grid-cols-2 gap-1.5">
              {SENSOR_OPTIONS.map((opt) => {
                const supported = isSensorSupported(opt.key);
                const active = sensorMode === opt.key;
                return (
                  <button
                    key={opt.key}
                    disabled={!supported}
                    onClick={() => supported && setSensorMode(opt.key)}
                    title={supported ? opt.label : "Disabled: Selected model was not trained for this sensor"}
                    className={`rounded-xl border px-2.5 py-2 text-left text-xs transition ${
                      !supported
                        ? "cursor-not-allowed border-slate-800/70 bg-slate-950/40 text-slate-600 line-through"
                        : active
                        ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-300"
                        : "border-slate-700 bg-slate-950/70 text-slate-300 hover:border-cyan-500/40"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
            {currentModelInfo && !currentModelInfo.supports_sar && (
              <p className="mt-2 text-[11px] text-amber-300/80">
                SAR inference is disabled for {currentModelInfo.label}. Select Unified Multi-Sensor for SAR.
              </p>
            )}
          </div>

          {/* Upload Card */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-200">
              <Upload className="h-4 w-4 text-emerald-400" />
              Satellite Imagery Input
            </h2>
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 px-4 py-4 text-center transition hover:border-emerald-500/60">
              <ImageIcon className="mb-1.5 h-5 w-5 text-slate-400" />
              <span className="text-xs font-medium text-slate-200">
                {loadingUpload ? "Loading image..." : "Upload Optical / Multispectral (PNG, JPG, GeoTIFF)"}
              </span>
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.tif,.tiff"
                className="hidden"
                onChange={(e) => handleFileUpload(e.target.files?.[0], "optical")}
              />
            </label>

            {currentModelInfo?.supports_sar && (
              <label className="mt-2.5 flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-950/70 px-3 py-2 text-xs text-violet-300 transition hover:border-violet-500/60">
                <Radar className="h-4 w-4" />
                <span>{sarUploaded ? "SAR Paired (Replace VV/VH GeoTIFF)" : "Optional: Upload Sentinel-1 SAR GeoTIFF"}</span>
                <input
                  type="file"
                  accept=".tif,.tiff"
                  className="hidden"
                  onChange={(e) => handleFileUpload(e.target.files?.[0], "sar")}
                />
              </label>
            )}

            <input
              type="text"
              value={sensorNote}
              onChange={(e) => setSensorNote(e.target.value)}
              placeholder="Optional sensor metadata (e.g., S2 L2A / S1 IW 2024)"
              className="mt-2.5 w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-1.5 text-[11px] text-slate-200 placeholder-slate-500"
            />

            {samples.length > 0 && (
              <div className="mt-3">
                <p className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Validation & Test Samples
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {samples.slice(0, 6).map((s) => (
                    <button
                      key={s.name}
                      onClick={() => handleLoadSample(s)}
                      className="rounded-lg border border-slate-700 bg-slate-800/80 px-2 py-1 text-[11px] text-slate-200 transition hover:border-emerald-500/50 hover:text-emerald-300"
                      title={s.suggested_query}
                    >
                      {s.name}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {uploaded && (
              <div className="mt-3 space-y-2 rounded-xl bg-slate-950/70 p-3 text-xs">
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <span className="text-slate-500">Dimensions:</span>{" "}
                    <span className="font-mono text-slate-200">
                      {uploaded.width}×{uploaded.height} ({uploaded.channels}ch)
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Georef:</span>{" "}
                    <span className="text-slate-200">
                      {uploaded.is_georeferenced ? uploaded.crs || "Yes" : "Pixel Space"}
                    </span>
                  </div>
                </div>
                {uploaded.global_preview_base64 && (
                  <div className="flex items-center gap-2 border-t border-slate-800 pt-2">
                    <Globe className="h-3.5 w-3.5 text-cyan-400" />
                    <span className="text-[11px] text-slate-400">Global Scene Preview</span>
                    <img
                      src={`data:image/png;base64,${uploaded.global_preview_base64}`}
                      alt="Global Preview"
                      className="ml-auto h-10 w-10 rounded border border-slate-700 object-cover"
                    />
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Text Queries Card */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-200">
              <Sparkles className="h-4 w-4 text-cyan-400" />
              Natural-Language Queries
            </h2>

            <div className="flex gap-2">
              <input
                type="text"
                value={newQuery}
                onChange={(e) => setNewQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && addQuery()}
                placeholder="e.g., Segment all buildings near rivers"
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
              />
              <button
                onClick={() => addQuery()}
                className="flex items-center gap-1 rounded-xl bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
              >
                <Plus className="h-3.5 w-3.5" />
                Add
              </button>
            </div>

            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {PRESET_QUERIES.map((pq) => (
                <button
                  key={pq}
                  onClick={() => addQuery(pq)}
                  className="rounded-full border border-slate-800 bg-slate-950/80 px-2.5 py-0.5 text-[11px] text-slate-400 hover:border-cyan-500/40 hover:text-cyan-300"
                >
                  + {pq}
                </button>
              ))}
            </div>

            <div className="mt-3 space-y-1.5">
              {queries.map((q, idx) => (
                <div
                  key={`${q}-${idx}`}
                  className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs"
                >
                  <span className="truncate pr-2 text-slate-200">{q}</span>
                  <button
                    onClick={() => removeQuery(idx)}
                    className="text-slate-500 hover:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>

            {/* Mask Controls */}
            <div className="mt-4 space-y-3 border-t border-slate-800 pt-4">
              <div className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 text-slate-300">
                  <Sliders className="h-3.5 w-3.5 text-emerald-400" />
                  Confidence Threshold
                </span>
                <span className="font-mono text-emerald-300">{threshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.1"
                max="0.9"
                step="0.05"
                value={threshold}
                onChange={(e) => setThreshold(parseFloat(e.target.value))}
                className="w-full accent-emerald-500"
              />

              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">Overlay Opacity</span>
                <span className="font-mono text-cyan-300">{opacity.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={opacity}
                onChange={(e) => setOpacity(parseFloat(e.target.value))}
                className="w-full accent-cyan-500"
              />

              <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
                <span>Enable Boundary Mask Refinement</span>
                <input
                  type="checkbox"
                  checked={refineMask}
                  onChange={(e) => setRefineMask(e.target.checked)}
                  className="h-4 w-4 accent-emerald-500"
                />
              </label>

              <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
                <span>Prompt-Invariant Query Ensembling</span>
                <input
                  type="checkbox"
                  checked={promptEnsemble}
                  onChange={(e) => setPromptEnsemble(e.target.checked)}
                  className="h-4 w-4 accent-cyan-500"
                />
              </label>

              <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
                <span>Multi-View Boundary TTA (3x Flip Avg)</span>
                <input
                  type="checkbox"
                  checked={flipTta}
                  onChange={(e) => setFlipTta(e.target.checked)}
                  className="h-4 w-4 accent-violet-500"
                />
              </label>
            </div>

            <button
              onClick={() => runSegmentation()}
              disabled={loadingSeg || !uploaded}
              className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loadingSeg ? (
                <>
                  <RefreshCw className="h-4 w-4 animate-spin" />
                  Segmenting...
                </>
              ) : (
                <>
                  <Layers className="h-4 w-4" />
                  Run Text-Guided Segmentation
                </>
              )}
            </button>

            {error && (
              <p className="mt-2 rounded-lg bg-rose-500/15 px-3 py-2 text-xs text-rose-300">
                {error}
              </p>
            )}
          </div>
        </section>

        {/* Main Viewport & Statistics */}
        <section className="space-y-5 lg:col-span-8">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                {["split", "overlay", "mask", "confidence"].map((mode) => (
                  <button
                    key={mode}
                    onClick={() => setViewMode(mode)}
                    className={`rounded-lg px-3 py-1 text-xs font-medium capitalize transition ${
                      viewMode === mode
                        ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                        : "bg-slate-800 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {mode === "split" ? "Side-by-Side" : mode === "confidence" ? "Confidence Map" : mode}
                  </button>
                ))}
              </div>

              {segResult && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    onClick={() => setSelectedIdx(-1)}
                    className={`rounded-full px-3 py-1 text-xs ${
                      selectedIdx === -1
                        ? "bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    All Queries
                  </button>
                  {segResult.results.map((r, i) => (
                    <button
                      key={r.job_id}
                      onClick={() => setSelectedIdx(i)}
                      className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs ${
                        selectedIdx === i
                          ? "bg-slate-700 text-white ring-1 ring-slate-500"
                          : "bg-slate-800 text-slate-400"
                      }`}
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{
                          backgroundColor: `rgb(${r.color_rgb.join(",")})`,
                        }}
                      />
                      <span className="max-w-[140px] truncate">{r.query}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            {!uploaded ? (
              <div className="flex h-80 flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-950/60 text-slate-500">
                <Satellite className="mb-2 h-10 w-10 text-slate-700" />
                <p className="text-sm">
                  Upload Optical / Multispectral / SAR imagery or load a validation sample to begin.
                </p>
              </div>
            ) : (
              <div
                className={`grid gap-4 ${
                  viewMode === "split" && (segResult || (sarUploaded && !sarUploaded.is_paired_sample))
                    ? "grid-cols-1 md:grid-cols-2"
                    : "grid-cols-1"
                }`}
              >
                {(viewMode === "split" || !segResult) && (
                  <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                    <div className="border-b border-slate-800 px-3 py-1.5 text-[11px] font-medium text-slate-400">
                      Original Satellite Image ({uploaded.sensor_type})
                    </div>
                    <img
                      src={`data:image/png;base64,${uploaded.preview_base64}`}
                      alt="Original Satellite"
                      className="max-h-[420px] w-full object-contain"
                    />
                  </div>
                )}

                {sarUploaded && !sarUploaded.is_paired_sample && viewMode === "split" && !segResult && (
                  <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                    <div className="border-b border-slate-800 px-3 py-1.5 text-[11px] font-medium text-violet-300">
                      Sentinel-1 SAR Visualization (VV/VH Log Backscatter)
                    </div>
                    <img
                      src={`data:image/png;base64,${sarUploaded.preview_base64}`}
                      alt="SAR Visualization"
                      className="max-h-[420px] w-full object-contain"
                    />
                  </div>
                )}

                {segResult && (viewMode === "split" || viewMode === "overlay") && displayedOverlay && (
                  <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                    <div className="border-b border-slate-800 px-3 py-1.5 text-[11px] font-medium text-emerald-300">
                      Segmentation Overlay ({segResult.model_variant} · {segResult.sensor_mode})
                    </div>
                    <img
                      src={displayedOverlay}
                      alt="Segmentation Overlay"
                      className="max-h-[420px] w-full object-contain"
                    />
                  </div>
                )}

                {segResult && viewMode === "mask" && displayedMask && (
                  <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                    <div className="border-b border-slate-800 px-3 py-1.5 text-[11px] font-medium text-cyan-300">
                      Binary Pixel Mask
                    </div>
                    <img
                      src={displayedMask}
                      alt="Binary Mask"
                      className="max-h-[420px] w-full object-contain"
                    />
                  </div>
                )}

                {segResult && viewMode === "confidence" && displayedConf && (
                  <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                    <div className="border-b border-slate-800 px-3 py-1.5 text-[11px] font-medium text-amber-300">
                      Pixel Confidence Heatmap
                    </div>
                    <img
                      src={displayedConf}
                      alt="Confidence Heatmap"
                      className="max-h-[420px] w-full object-contain"
                    />
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Per-Query Metrics & Export */}
          {segResult && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                  <Activity className="h-4 w-4 text-emerald-400" />
                  Segmentation Statistics & Export
                </h3>
                <span className="font-mono text-xs text-slate-400">
                  Total Time: {segResult.total_inference_time_ms.toFixed(1)} ms
                </span>
              </div>

              <div className="space-y-3">
                {segResult.results.map((r) => (
                  <div
                    key={r.job_id}
                    className="flex flex-col justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/70 p-3 sm:flex-row sm:items-center"
                  >
                    <div className="space-y-1">
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{
                            backgroundColor: `rgb(${r.color_rgb.join(",")})`,
                          }}
                        />
                        <span className="text-xs font-semibold text-white">
                          {r.query}
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-3 text-[11px] text-slate-400">
                        <span>
                          Confidence:{" "}
                          <strong className="text-emerald-300">
                            {(r.confidence_score * 100).toFixed(1)}%
                          </strong>
                        </span>
                        <span>
                          Area:{" "}
                          <strong className="text-cyan-300">
                            {(r.segmented_area_ratio * 100).toFixed(2)}%
                          </strong>{" "}
                          ({r.segmented_pixels.toLocaleString()} px)
                        </span>
                        <span>
                          Latency:{" "}
                          <strong className="text-slate-200">
                            {r.inference_time_ms.toFixed(1)} ms
                          </strong>{" "}
                          ({r.num_tiles} tiles)
                        </span>
                        {r.alpha_optical !== null && r.alpha_sar !== null && (
                          <span>
                            Gate:{" "}
                            <strong className="text-violet-300">
                              Opt {(r.alpha_optical * 100).toFixed(0)}% / SAR {(r.alpha_sar * 100).toFixed(0)}%
                            </strong>
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-1.5">
                      {[
                        { fmt: "png", label: "PNG" },
                        { fmt: "geotiff", label: "GeoTIFF" },
                        { fmt: "geojson", label: "GeoJSON" },
                      ].map((exp) => (
                        <a
                          key={exp.fmt}
                          href={`/api/export/${r.job_id}?fmt=${exp.fmt}`}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 transition hover:border-emerald-500/50 hover:text-emerald-300"
                        >
                          <Download className="h-3 w-3" />
                          {exp.label}
                        </a>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Query History */}
          {history.length > 0 && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
              <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-200">
                <History className="h-4 w-4 text-slate-400" />
                Recent Query History (SQLite)
              </h3>
              <div className="max-h-44 space-y-1.5 overflow-y-auto pr-1">
                {history.map((h) => (
                  <div
                    key={h.job_id}
                    onClick={() => addQuery(h.query)}
                    className="flex cursor-pointer items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-1.5 text-xs hover:border-cyan-500/40"
                  >
                    <span className="truncate text-slate-300">
                      <span className="text-slate-500">[{h.filename}]</span> {h.query}
                    </span>
                    <span className="ml-3 shrink-0 font-mono text-[11px] text-slate-400">
                      {(h.segmented_area_ratio * 100).toFixed(1)}% ·{" "}
                      {h.inference_time_ms.toFixed(0)}ms
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
