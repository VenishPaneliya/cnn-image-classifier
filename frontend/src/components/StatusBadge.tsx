import type { Health } from "../api/client";

interface Props {
  health: Health | null;
  error: boolean;
}

export function StatusBadge({ health, error }: Props) {
  const state = error ? "down" : !health ? "checking" : health.model_loaded ? "ready" : "degraded";
  const text = {
    down: "service offline",
    checking: "connecting…",
    ready: "model ready",
    degraded: "no model loaded",
  }[state];

  return (
    <span className={`status status--${state}`} role="status">
      <span className="status__dot" aria-hidden="true" />
      {text}
    </span>
  );
}
