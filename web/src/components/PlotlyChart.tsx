import { useEffect, useRef } from "react";
import Plotly, {
  type PlotClickEvent,
  type PlotConfig,
  type PlotData,
  type PlotLayout,
  type PlotlyHTMLElement,
} from "plotly.js-dist-min";

interface PlotlyChartProps {
  data: PlotData[];
  layout: PlotLayout;
  config?: PlotConfig;
  className?: string;
  height?: number;
  ariaLabel?: string;
  onClick?: (event: PlotClickEvent) => void;
}

const DEFAULT_CONFIG: PlotConfig = {
  responsive: true,
  displayModeBar: false,
};

export function PlotlyChart({
  data,
  layout,
  config,
  className = "",
  height = 240,
  ariaLabel,
  onClick,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const onClickRef = useRef(onClick);
  onClickRef.current = onClick;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    let cancelled = false;
    const mergedLayout: PlotLayout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(15, 23, 42, 0.55)",
      font: {
        family: "Inter, ui-sans-serif, system-ui, sans-serif",
        color: "#cbd5e1",
        size: 11,
      },
      ...layout,
    };

    const mergedConfig: PlotConfig = {
      ...DEFAULT_CONFIG,
      ...config,
    };

    void Plotly.react(el, data, mergedLayout, mergedConfig).then((gd: PlotlyHTMLElement) => {
      if (cancelled) return;
      if (gd.removeAllListeners) {
        gd.removeAllListeners("plotly_click");
      }
      if (gd.on && onClickRef.current) {
        gd.on("plotly_click", (evt: PlotClickEvent) => {
          onClickRef.current?.(evt);
        });
      }
    });

    return () => {
      cancelled = true;
    };
  }, [data, layout, config]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const ro = new ResizeObserver(() => {
      if (el.clientWidth > 0 && el.clientHeight > 0) {
        try {
          Plotly.Plots.resize(el);
        } catch {
          // Ignore resize before initial mount finishes
        }
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      try {
        Plotly.purge(el);
      } catch {
        // Ignore cleanup errors on unmount
      }
    };
  }, []);

  return (
    <div
      ref={containerRef}
      role="img"
      aria-label={ariaLabel}
      className={`w-full ${className}`}
      style={{ height: `${height}px` }}
    />
  );
}
