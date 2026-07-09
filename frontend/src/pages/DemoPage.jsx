import { useState } from "react";
import { Button } from "@/components/ui/button";
import { ImageCard } from "@/components/ImageCard";
import { getDemo, MODEL_FAMILIES } from "@/services/api";
import axios from "axios";

export function DemoPage() {
  const [loadingImages, setLoadingImages] = useState(false);
  const [loadingCompare, setLoadingCompare] = useState(false);
  const [error, setError] = useState(null);
  const [seed, setSeed] = useState(null);
  const [grayscales, setGrayscales] = useState([]);
  const [selectedFamily, setSelectedFamily] = useState(MODEL_FAMILIES[0]);
  const [comparedFamily, setComparedFamily] = useState(null);
  const [l1Results, setL1Results] = useState([]);
  const [ganResults, setGanResults] = useState([]);
  const [uncertaintyData, setUncertaintyData] = useState({});
  const [uncertaintyLoading, setUncertaintyLoading] = useState({});

  // Step 1 — pick random images, store seed
  const handleGenerateImages = async () => {
    setLoadingImages(true);
    setError(null);
    setL1Results([]);
    setGanResults([]);
    setUncertaintyData({});
    setComparedFamily(null);

    try {
      const data = await getDemo(5, MODEL_FAMILIES[0].l1, null);
      setSeed(data.seed);
      setGrayscales(
        data.results.map((r) => ({
          id: r.id,
          path: r.path,
          grayscale: r.grayscale,
        })),
      );
    } catch (e) {
      setError(e.response?.data?.detail || "Something went wrong.");
    } finally {
      setLoadingImages(false);
    }
  };

  // Step 2 — run selected family on same seed
  const handleCompare = async () => {
    if (seed === null) return;
    setLoadingCompare(true);
    setError(null);
    setUncertaintyData({});

    try {
      const [l1Data, ganData] = await Promise.all([
        getDemo(5, selectedFamily.l1, seed),
        getDemo(5, selectedFamily.gan, seed),
      ]);
      setL1Results(l1Data.results);
      setGanResults(ganData.results);
      setComparedFamily(selectedFamily);
    } catch (e) {
      setError(e.response?.data?.detail || "Something went wrong.");
    } finally {
      setLoadingCompare(false);
    }
  };

  const handleUncertainty = async (id, path) => {
    setUncertaintyLoading((prev) => ({ ...prev, [id]: true }));
    try {
      const res = await axios.get("http://localhost:8000/demo/uncertainty", {
        params: { path },
      });
      setUncertaintyData((prev) => ({ ...prev, [id]: res.data }));
    } catch (e) {
      console.error(e);
    } finally {
      setUncertaintyLoading((prev) => ({ ...prev, [id]: false }));
    }
  };

  return (
    <div className="max-w-7xl mx-auto px-4 py-8 space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Demo</h1>
        <p className="text-muted-foreground text-sm mt-1">
          Pick a set of images, then compare how different architectures
          colorize them.
        </p>
      </div>

      {/* Step 1 */}
      <div className="flex items-center gap-4">
        <Button onClick={handleGenerateImages} disabled={loadingImages}>
          {loadingImages ? "Loading..." : "Generate Images"}
        </Button>
        {seed !== null && (
          <span className="text-xs text-muted-foreground">Seed: {seed}</span>
        )}
      </div>

      {/* Step 2 — only shown after images are loaded */}
      {grayscales.length > 0 && (
        <div className="flex items-center gap-4 flex-wrap">
          <select
            value={selectedFamily.label}
            onChange={(e) => {
              const family = MODEL_FAMILIES.find(
                (f) => f.label === e.target.value,
              );
              setSelectedFamily(family);
            }}
            className="border border-input rounded-md px-3 py-2 text-sm bg-background"
          >
            {MODEL_FAMILIES.map((f) => (
              <option key={f.label} value={f.label}>
                {f.label}
              </option>
            ))}
          </select>
          <Button
            onClick={handleCompare}
            disabled={loadingCompare}
            variant="outline"
          >
            {loadingCompare ? "Comparing..." : "Compare"}
          </Button>
        </div>
      )}

      {error && <p className="text-destructive text-sm">{error}</p>}

      {/* Results grid */}
      {grayscales.length > 0 && (
        <div className="space-y-10">
          {grayscales.map((g, i) => (
            <div key={g.id} className="space-y-2">
              <p className="text-sm font-medium text-muted-foreground">
                Image {g.id + 1}
              </p>
              <div className="grid grid-cols-4 gap-3">
                <ImageCard title="Grayscale" src={g.grayscale} badge="Input" />

                <ImageCard
                  title={
                    comparedFamily
                      ? `${comparedFamily.label} — L1`
                      : "L1 Output"
                  }
                  src={l1Results[i]?.colorized}
                  badge="L1"
                />

                <ImageCard
                  title={
                    comparedFamily
                      ? `${comparedFamily.label} — GAN`
                      : "GAN Output"
                  }
                  src={ganResults[i]?.colorized}
                  badge="GAN"
                />

                {uncertaintyData[g.id] ? (
                  <ImageCard
                    title="Uncertainty"
                    src={uncertaintyData[g.id].heatmap}
                    badge="Uncertainty"
                  />
                ) : (
                  <div className="flex flex-col items-center justify-center border-2 border-dashed border-muted-foreground/25 rounded-lg gap-3 p-6">
                    <p className="text-sm text-muted-foreground text-center">
                      Show uncertainty?
                    </p>
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={uncertaintyLoading[g.id]}
                      onClick={() => handleUncertainty(g.id, g.path)}
                    >
                      {uncertaintyLoading[g.id] ? "Analyzing..." : "Show"}
                    </Button>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
