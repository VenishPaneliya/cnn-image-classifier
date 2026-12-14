import type { Prediction } from "../api/client";

interface Props {
  prediction: Prediction | null;
  classNames: [string, string];
  busy: boolean;
  error: string | null;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export function ResultPanel({ prediction, classNames, busy, error }: Props) {
  if (error) {
    return (
      <div className="result result--error" role="alert">
        <p className="result__kicker">Could not read this image</p>
        <p className="result__msg">{error}</p>
      </div>
    );
  }

  if (busy) {
    return (
      <div className="result" aria-live="polite">
        <p className="result__kicker">Reading the image…</p>
        <p className="result__verdict result__verdict--muted">—</p>
      </div>
    );
  }

  if (!prediction) {
    return (
      <div className="result">
        <p className="result__kicker">Awaiting a sample</p>
        <p className="result__verdict result__verdict--muted">—</p>
        <p className="result__note">
          The needle points to the model's probability for <em>{classNames[1]}</em>. Left of
          centre reads as <em>{classNames[0]}</em>.
        </p>
      </div>
    );
  }

  const [neg, pos] = classNames;
  return (
    <div className="result" aria-live="polite">
      <p className="result__kicker">The model reads</p>
      <p className={`result__verdict result__verdict--${prediction.label === pos ? "pos" : "neg"}`}>
        {prediction.label}
      </p>
      <dl className="readout">
        <div>
          <dt>confidence</dt>
          <dd>{pct(prediction.confidence)}</dd>
        </div>
        <div>
          <dt>p({neg})</dt>
          <dd>{pct(prediction.probabilities[neg] ?? 0)}</dd>
        </div>
        <div>
          <dt>p({pos})</dt>
          <dd>{pct(prediction.probabilities[pos] ?? 0)}</dd>
        </div>
        <div>
          <dt>latency</dt>
          <dd>{prediction.latency_ms.toFixed(0)} ms</dd>
        </div>
      </dl>
    </div>
  );
}
