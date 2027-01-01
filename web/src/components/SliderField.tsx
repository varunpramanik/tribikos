import { useEffect, useId, useState, type CSSProperties, type KeyboardEvent } from "react";
import { Info } from "lucide-react";

interface SliderFieldProps {
  label: string;
  symbol?: string;
  unit: string;
  value: number;
  min: number;
  max: number;
  step: number;
  decimals?: number;
  tooltip: string;
  showNumericInput?: boolean;
  accentColor?: string;
  onChange: (nextValue: number) => void;
}

export function SliderField({
  label,
  symbol,
  unit,
  value,
  min,
  max,
  step,
  decimals = 2,
  tooltip,
  showNumericInput = false,
  accentColor,
  onChange,
}: SliderFieldProps) {
  const inputId = useId();
  const clamped = Math.min(max, Math.max(min, value));
  const pct = max > min ? ((clamped - min) / (max - min)) * 100 : 0;

  const formattedVal =
    Number.isInteger(step) && decimals === 0
      ? String(Math.round(value))
      : value.toFixed(decimals);

  // Local draft string for glitch-free decimal typing (e.g. "", "7.", "0.50", "7.03")
  const [draftText, setDraftText] = useState(formattedVal);
  const [isFocused, setIsFocused] = useState(false);

  useEffect(() => {
    if (!isFocused) {
      setDraftText(formattedVal);
    }
  }, [formattedVal, isFocused]);

  const sliderStyle = {
    "--slider-progress": `${pct.toFixed(2)}%`,
    ...(accentColor ? { "--slider-fill-color": accentColor } : {}),
  } as CSSProperties;

  function commitDraft() {
    const trimmed = draftText.trim();
    if (trimmed === "") {
      setDraftText(formattedVal);
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) {
      setDraftText(formattedVal);
      return;
    }
    const nextClamped = Math.min(max, Math.max(min, parsed));
    const rounded = Number(nextClamped.toFixed(decimals));
    onChange(rounded);
    setDraftText(rounded.toFixed(decimals));
  }

  function handleNumericKeyDown(e: KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter") {
      e.preventDefault();
      commitDraft();
      e.currentTarget.blur();
    } else if (e.key === "Escape") {
      e.preventDefault();
      setDraftText(formattedVal);
      e.currentTarget.blur();
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const delta = e.key === "ArrowUp" ? step : -step;
      const nextClamped = Math.min(max, Math.max(min, Number((value + delta).toFixed(decimals))));
      onChange(nextClamped);
      setDraftText(nextClamped.toFixed(decimals));
    }
  }

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-2 text-xs">
        <label
          htmlFor={inputId}
          className="flex items-center gap-1.5 font-medium text-slate-200 leading-tight"
        >
          <span>{label}</span>
          {symbol && (
            <span className="font-mono-num text-[11px] text-slate-400">({symbol})</span>
          )}
          <span
            className="inline-flex text-slate-500 hover:text-cyan-300 cursor-help"
            title={tooltip}
          >
            <Info className="h-3.5 w-3.5" aria-hidden="true" />
          </span>
        </label>

        {showNumericInput ? (
          <div className="flex items-center gap-1">
            <input
              type="text"
              inputMode="decimal"
              aria-label={`${label} numeric input (${unit})`}
              value={draftText}
              onFocus={() => setIsFocused(true)}
              onBlur={() => {
                setIsFocused(false);
                commitDraft();
              }}
              onKeyDown={handleNumericKeyDown}
              onChange={(e) => {
                const raw = e.target.value;
                setDraftText(raw);
                const trimmed = raw.trim();
                if (trimmed !== "" && !/[.-]$/.test(trimmed)) {
                  const parsed = Number(trimmed);
                  if (Number.isFinite(parsed) && parsed >= min && parsed <= max) {
                    onChange(parsed);
                  }
                }
              }}
              className="font-mono-num w-16 rounded border border-slate-700 bg-slate-900/90 px-1.5 py-0.5 text-right text-xs text-cyan-200 focus:border-cyan-400"
            />
            <span className="font-mono-num text-[11px] text-slate-400">{unit}</span>
          </div>
        ) : (
          <span className="font-mono-num text-xs font-semibold text-cyan-200">
            {formattedVal}{" "}
            <span className="font-normal text-[11px] text-slate-400">{unit}</span>
          </span>
        )}
      </div>

      <input
        id={inputId}
        type="range"
        min={min}
        max={max}
        step={step}
        value={clamped}
        aria-valuetext={`${formattedVal} ${unit}`}
        style={sliderStyle}
        onPointerDown={() => {
          window.getSelection()?.removeAllRanges();
        }}
        onFocus={() => {
          window.getSelection()?.removeAllRanges();
        }}
        onChange={(e) => {
          const next = Number(e.target.value);
          if (Number.isFinite(next)) {
            onChange(next);
          }
        }}
        className="tribikos-slider"
      />

      <div className="flex justify-between font-mono-num text-[10px] text-slate-500 -mt-1">
        <span>
          {min} {unit}
        </span>
        <span>
          {max} {unit}
        </span>
      </div>
    </div>
  );
}
