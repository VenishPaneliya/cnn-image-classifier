interface Props {
  /** Probability of the right-hand class (sad), 0..1. null = idle. */
  value: number | null;
  leftLabel: string;
  rightLabel: string;
  busy?: boolean;
}

const CX = 160;
const CY = 160;
const R = 128;

function polar(angleDeg: number, radius: number) {
  const a = (angleDeg * Math.PI) / 180;
  return { x: CX + radius * Math.cos(a), y: CY + radius * Math.sin(a) };
}

/** An analog dial: needle sweeps from left (0) to right (1). */
export function MoodGauge({ value, leftLabel, rightLabel, busy }: Props) {
  // 0 -> 180deg (left), 1 -> 360deg (right)
  const angle = value === null ? 270 : 180 + value * 180;
  const ticks = Array.from({ length: 41 }, (_, i) => i);

  return (
    <figure className={`gauge ${busy ? "gauge--busy" : ""}`} aria-hidden="true">
      <svg viewBox="0 0 320 190" role="presentation">
        <defs>
          <linearGradient id="arc" x1="0" x2="1">
            <stop offset="0%" stopColor="var(--happy)" />
            <stop offset="50%" stopColor="var(--ink-soft)" />
            <stop offset="100%" stopColor="var(--sad)" />
          </linearGradient>
        </defs>
        <path
          d={`M ${CX - R} ${CY} A ${R} ${R} 0 0 1 ${CX + R} ${CY}`}
          fill="none"
          stroke="url(#arc)"
          strokeWidth="10"
          strokeLinecap="round"
          opacity="0.9"
        />
        {ticks.map((i) => {
          const a = 180 + (i / 40) * 180;
          const major = i % 10 === 0;
          const p1 = polar(a, R - 14);
          const p2 = polar(a, R - (major ? 30 : 21));
          return (
            <line
              key={i}
              x1={p1.x}
              y1={p1.y}
              x2={p2.x}
              y2={p2.y}
              stroke="var(--ink)"
              strokeWidth={major ? 1.6 : 0.8}
              opacity={major ? 0.85 : 0.4}
            />
          );
        })}
        {[0, 0.5, 1].map((v) => {
          const p = polar(180 + v * 180, R - 46);
          return (
            <text key={v} x={p.x} y={p.y + 4} className="gauge__num" textAnchor="middle">
              {v.toFixed(1)}
            </text>
          );
        })}
        <g className="gauge__needle" style={{ transform: `rotate(${angle - 270}deg)` }}>
          <line x1={CX} y1={CY + 14} x2={CX} y2={CY - R + 8} stroke="var(--accent)" strokeWidth="3" strokeLinecap="round" />
        </g>
        <circle cx={CX} cy={CY} r="9" fill="var(--ink)" />
        <circle cx={CX} cy={CY} r="3.5" fill="var(--accent)" />
      </svg>
      <figcaption className="gauge__labels">
        <span>{leftLabel}</span>
        <span>{rightLabel}</span>
      </figcaption>
    </figure>
  );
}
