import { useState, useEffect } from "react";
import { Button } from "@/components/ui/button";
import { getGrid, getCategories, MODEL_FAMILIES } from "@/services/api";

const MODEL_OPTIONS = MODEL_FAMILIES.flatMap((f) => [
  { value: f.l1, label: `${f.label} — L1` },
  { value: f.gan, label: `${f.label} — GAN` },
]);

export function GridPage() {
  const [categories, setCategories] = useState([]);
  const [selectedCategory, setSelectedCategory] = useState("");
  const [selectedModels, setSelectedModels] = useState(["dynamic_gan"]);
  const [n, setN] = useState(25);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState([]);
  const [models, setModels] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    getCategories().then((data) => setCategories(data.categories));
  }, []);

  const toggleModel = (value) => {
    setSelectedModels((prev) =>
      prev.includes(value) ? prev.filter((m) => m !== value) : [...prev, value],
    );
  };

  const handleLoad = async () => {
    if (selectedModels.length === 0) return;
    setLoading(true);
    setError(null);
    setResults([]);
    try {
      const data = await getGrid(
        n,
        selectedModels,
        null,
        selectedCategory || null,
      );
      setResults(data.results);
      setModels(data.models);
    } catch (e) {
      setError(e.response?.data?.detail || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  const columnHeaders =
    results.length > 0
      ? [
          "Grayscale",
          ...models.map(
            (m) => MODEL_OPTIONS.find((o) => o.value === m)?.label || m,
          ),
          "Ground Truth",
        ]
      : [];

  return (
    <div className="w-full px-6 py-8 space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Analysis Grid</h1>
        <p className="text-muted-foreground text-sm mt-1">
          Each row is one image. Columns show grayscale, model outputs, and
          ground truth.
        </p>
      </div>

      {/* Controls */}
      <div className="space-y-4">
        <div>
          <p className="text-sm font-medium mb-2">Select models to compare:</p>
          <div className="flex flex-wrap gap-2">
            {MODEL_OPTIONS.map((m) => (
              <button
                key={m.value}
                onClick={() => toggleModel(m.value)}
                className={`text-xs px-3 py-1.5 rounded-full border transition-colors
                  ${
                    selectedModels.includes(m.value)
                      ? "bg-primary text-primary-foreground border-primary"
                      : "bg-background text-muted-foreground border-input hover:border-foreground"
                  }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-4 flex-wrap">
          <select
            value={selectedCategory}
            onChange={(e) => setSelectedCategory(e.target.value)}
            className="border border-input rounded-md px-3 py-2 text-sm bg-background"
          >
            <option value="">All categories</option>
            {categories.map((c) => (
              <option key={c.value} value={c.value}>
                {c.label}
              </option>
            ))}
          </select>

          <select
            value={n}
            onChange={(e) => setN(Number(e.target.value))}
            className="border border-input rounded-md px-3 py-2 text-sm bg-background"
          >
            <option value={5}>5 images</option>
            <option value={10}>10 images</option>
            <option value={25}>25 images</option>
            <option value={50}>50 images</option>
          </select>

          <Button
            onClick={handleLoad}
            disabled={loading || selectedModels.length === 0}
          >
            {loading ? "Loading..." : "Load Grid"}
          </Button>

          {loading && (
            <p className="text-xs text-muted-foreground">
              Running {selectedModels.length} model(s) on {n} images...
            </p>
          )}
        </div>
      </div>

      {error && <p className="text-destructive text-sm">{error}</p>}

      {/* Grid — paper style, full width */}
      {results.length > 0 && (
        <div className="overflow-x-auto">
          {(() => {
            const totalCols = columnHeaders.length;
            const imgSize = `calc((100vw - 80px) / ${totalCols})`;

            return (
              <table className="border-collapse w-full">
                <thead>
                  <tr>
                    <th className="text-xs font-semibold text-muted-foreground pb-2 text-center w-6">
                      #
                    </th>
                    {columnHeaders.map((header, i) => (
                      <th
                        key={i}
                        className={`text-xs font-semibold pb-2 text-center
                          ${
                            header === "Grayscale"
                              ? "text-muted-foreground"
                              : header === "Ground Truth"
                                ? "text-green-600"
                                : header.includes("GAN")
                                  ? "text-orange-500"
                                  : "text-blue-500"
                          }`}
                        style={{ width: imgSize }}
                      >
                        {header}
                      </th>
                    ))}
                  </tr>
                </thead>

                <tbody>
                  {results.map((r, rowIdx) => (
                    <>
                      {rowIdx > 0 && (
                        <tr key={`sep-${rowIdx}`}>
                          <td
                            colSpan={columnHeaders.length + 1}
                            className="py-1"
                          >
                            <div className="border-t-2 border-border" />
                          </td>
                        </tr>
                      )}
                      <tr key={r.id}>
                        <td className="text-xs text-muted-foreground text-center pr-2 align-middle">
                          {rowIdx + 1}
                        </td>

                        <td className="p-1">
                          <img
                            src={`data:image/png;base64,${r.grayscale}`}
                            className="object-cover rounded border border-border w-full"
                            style={{ height: imgSize }}
                            alt="grayscale"
                          />
                        </td>

                        {models.map((m) => (
                          <td key={m} className="p-1">
                            {r.colorized[m] ? (
                              <img
                                src={`data:image/png;base64,${r.colorized[m]}`}
                                className="object-cover rounded border border-border w-full"
                                style={{ height: imgSize }}
                                alt={m}
                              />
                            ) : (
                              <div
                                className="bg-muted rounded border border-border w-full"
                                style={{ height: imgSize }}
                              />
                            )}
                          </td>
                        ))}

                        <td className="p-1">
                          <img
                            src={`data:image/png;base64,${r.ground_truth}`}
                            className="object-cover rounded border-2 border-green-500 w-full"
                            style={{ height: imgSize }}
                            alt="ground truth"
                          />
                        </td>
                      </tr>
                    </>
                  ))}
                </tbody>
              </table>
            );
          })()}
        </div>
      )}
    </div>
  );
}
