import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, validateFile, type Health, type ModelInfo, type Prediction } from "./api/client";
import { Dropzone } from "./components/Dropzone";
import { MoodGauge } from "./components/MoodGauge";
import { ResultPanel } from "./components/ResultPanel";
import { StatusBadge } from "./components/StatusBadge";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const inflight = useRef<AbortController | null>(null);

  useEffect(() => {
    let cancelled = false;
    const check = () =>
      api
        .health()
        .then((h) => !cancelled && (setHealth(h), setHealthError(false)))
        .catch(() => !cancelled && setHealthError(true));
    check();
    api.model().then((m) => !cancelled && setModel(m)).catch(() => undefined);
    const id = window.setInterval(check, 15000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, []);

  useEffect(() => () => void (previewUrl && URL.revokeObjectURL(previewUrl)), [previewUrl]);

  const classify = useCallback(async (file: File) => {
    inflight.current?.abort();
    setPrediction(null);
    const invalid = validateFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    if (invalid) {
      setError(invalid);
      return;
    }
    setError(null);
    setBusy(true);
    const ctrl = new AbortController();
    inflight.current = ctrl;
    try {
      setPrediction(await api.predict(file, ctrl.signal));
    } catch (e) {
      if (ctrl.signal.aborted) return;
      setError(e instanceof ApiError ? e.message : "Something went wrong.");
    } finally {
      if (inflight.current === ctrl) setBusy(false);
    }
  }, []);

  const classNames: [string, string] =
    Array.isArray(model?.class_names) && model.class_names.length === 2
      ? [model.class_names[0], model.class_names[1]]
      : ["happy", "sad"];
  const gaugeValue = prediction ? (prediction.probabilities[classNames[1]] ?? null) : null;
  const acc = model?.test_metrics?.accuracy;

  return (
    <div className="page">
      <header className="masthead">
        <div className="masthead__brand">
          <span className="masthead__no">No. 01</span>
          <span className="masthead__name">Mood Meter</span>
        </div>
        <StatusBadge health={health} error={healthError} />
      </header>

      <main className="layout">
        <section className="intro">
          <h1>
            Is this face <em className="ink-happy">happy</em> or <em className="ink-sad">sad</em>?
          </h1>
          <p className="lede">
            A three-layer convolutional network looks at a photo and gives one number: the
            chance that the face is sad. Drop in a portrait and watch the needle.
          </p>
        </section>

        <section className="bench" aria-label="Classifier">
          <Dropzone previewUrl={previewUrl} onFile={classify} disabled={healthError} />
          <div className="instrument">
            <MoodGauge value={gaugeValue} leftLabel={classNames[0]} rightLabel={classNames[1]} busy={busy} />
            <ResultPanel prediction={prediction} classNames={classNames} busy={busy} error={error} />
          </div>
        </section>
      </main>

      <footer className="colophon">
        <span>CNN · 256×256 RGB · sigmoid output · threshold {model?.threshold ?? 0.5}</span>
        <span>
          model {model?.model_version ?? "—"}
          {typeof acc === "number" && ` · held-out accuracy ${(acc * 100).toFixed(1)}%`}
        </span>
      </footer>
    </div>
  );
}
