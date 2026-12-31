declare module "plotly.js-dist-min" {
  export type PlotData = Record<string, unknown>;
  export type PlotLayout = Record<string, unknown>;
  export type PlotConfig = Record<string, unknown>;

  export interface PlotClickPoint {
    x?: number | string;
    y?: number | string;
    z?: number;
    pointIndex?: number | [number, number];
    curveNumber?: number;
  }

  export interface PlotClickEvent {
    points: PlotClickPoint[];
  }

  export interface PlotlyHTMLElement extends HTMLDivElement {
    on?: (eventName: string, handler: (data: PlotClickEvent) => void) => void;
    removeAllListeners?: (eventName: string) => void;
  }

  interface PlotlyStatic {
    react(
      root: HTMLElement,
      data: PlotData[],
      layout?: PlotLayout,
      config?: PlotConfig,
    ): Promise<PlotlyHTMLElement>;
    purge(root: HTMLElement): void;
    Plots: {
      resize(root: HTMLElement): void;
    };
  }

  const Plotly: PlotlyStatic;
  export default Plotly;
}
