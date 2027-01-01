import { useRef, type KeyboardEvent } from "react";
import { Activity, BarChart3, Flame } from "lucide-react";
import type { EngineName, SimulateResponse, SweepResponse } from "../types/api";
import { CascadeTab } from "./CascadeTab";
import { DiurnalTab } from "./DiurnalTab";
import { ExergyTradespaceTab } from "./ExergyTradespaceTab";

export type TelemetryTabId = "diurnal" | "cascade" | "exergy";

interface TelemetryDeckProps {
  activeTab: TelemetryTabId;
  onTabChange: (tab: TelemetryTabId) => void;
  simulation: SimulateResponse | null;
  engine: EngineName;
  mojoAvailable: boolean;
  sweep: SweepResponse | null;
  sweepLoading: boolean;
  sweepStale: boolean;
  sweepError: string | null;
  onRunSweep: (opts?: { engineOverride?: EngineName; compact?: boolean }) => void;
  onSelectOperatingPoint: (nStages: number, concRatio: number) => void;
}

const TABS: Array<{ id: TelemetryTabId; label: string; fullLabel: string }> = [
  { id: "diurnal", label: "24-Hr Diurnal", fullLabel: "24-Hr Diurnal Dynamics" },
  { id: "cascade", label: "Stage Waterfall", fullLabel: "Stage Cascade Waterfall" },
  { id: "exergy", label: "Exergy & 2D Sweep", fullLabel: "Exergy Losses & 2D Trade-Space" },
];

export function TelemetryDeck({
  activeTab,
  onTabChange,
  simulation,
  engine,
  mojoAvailable,
  sweep,
  sweepLoading,
  sweepStale,
  sweepError,
  onRunSweep,
  onSelectOperatingPoint,
}: TelemetryDeckProps) {
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  function handleTabKeyDown(e: KeyboardEvent<HTMLButtonElement>, idx: number) {
    let nextIdx: number | null = null;
    if (e.key === "ArrowRight") {
      nextIdx = (idx + 1) % TABS.length;
    } else if (e.key === "ArrowLeft") {
      nextIdx = (idx - 1 + TABS.length) % TABS.length;
    } else if (e.key === "Home") {
      nextIdx = 0;
    } else if (e.key === "End") {
      nextIdx = TABS.length - 1;
    }
    if (nextIdx !== null) {
      e.preventDefault();
      const targetTab = TABS[nextIdx];
      if (targetTab) {
        onTabChange(targetTab.id);
        tabRefs.current[nextIdx]?.focus();
      }
    }
  }

  return (
    <section
      aria-label="Simulation telemetry deck"
      className="flex flex-col min-h-0 min-w-0 bg-[#080d1a] overflow-hidden"
    >
      {/* Single-row Accessible Tablist */}
      <div
        role="tablist"
        aria-label="Telemetry views"
        className="grid grid-cols-3 gap-1 min-w-0 border-b border-slate-800/90 bg-[#0b1222]/90 px-2 pt-1.5"
      >
        {TABS.map((tab, idx) => {
          const selected = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              ref={(el) => {
                tabRefs.current[idx] = el;
              }}
              id={`telemetry-tab-${tab.id}`}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls={`telemetry-panel-${tab.id}`}
              tabIndex={selected ? 0 : -1}
              title={tab.fullLabel}
              onClick={() => onTabChange(tab.id)}
              onKeyDown={(e) => handleTabKeyDown(e, idx)}
              className={`tribikos-tab inline-flex min-w-0 items-center justify-center gap-1 px-2 py-1.5 text-[11px] font-medium transition-colors min-h-[34px] ${
                selected ? "text-cyan-200" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {tab.id === "diurnal" && (
                <Activity className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              )}
              {tab.id === "cascade" && (
                <BarChart3 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              )}
              {tab.id === "exergy" && (
                <Flame className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              )}
              <span className="truncate" title={tab.fullLabel}>
                {tab.label}
              </span>
            </button>
          );
        })}
      </div>

      {/* Tab Panels */}
      <div className="flex-1 overflow-y-auto p-3.5">
        {!simulation ? (
          <div className="flex h-64 items-center justify-center text-xs text-slate-400">
            Initializing multi-physics telemetry…
          </div>
        ) : (
          <>
            <div
              id="telemetry-panel-diurnal"
              role="tabpanel"
              aria-labelledby="telemetry-tab-diurnal"
              hidden={activeTab !== "diurnal"}
            >
              {activeTab === "diurnal" && <DiurnalTab simulation={simulation} />}
            </div>

            <div
              id="telemetry-panel-cascade"
              role="tabpanel"
              aria-labelledby="telemetry-tab-cascade"
              hidden={activeTab !== "cascade"}
            >
              {activeTab === "cascade" && <CascadeTab simulation={simulation} />}
            </div>

            <div
              id="telemetry-panel-exergy"
              role="tabpanel"
              aria-labelledby="telemetry-tab-exergy"
              hidden={activeTab !== "exergy"}
            >
              {activeTab === "exergy" && (
                <ExergyTradespaceTab
                  simulation={simulation}
                  engine={engine}
                  mojoAvailable={mojoAvailable}
                  sweep={sweep}
                  sweepLoading={sweepLoading}
                  sweepStale={sweepStale}
                  sweepError={sweepError}
                  onRunSweep={onRunSweep}
                  onSelectOperatingPoint={onSelectOperatingPoint}
                />
              )}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
