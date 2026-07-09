import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ImageUploader } from "@/components/ImageUploader";
import { ImageCard } from "@/components/ImageCard";
import { useColorizer } from "@/hooks/useColorizer";
import { MODEL_FAMILIES } from "@/services/api";

export function UploadPage() {
  const [file, setFile] = useState(null);
  const [activeTab, setActiveTab] = useState("colorize");
  const [selectedFamily, setSelectedFamily] = useState(MODEL_FAMILIES[0]);
  const { loading, error, result, colorize, getUncertaintyMap, reset } =
    useColorizer();

  const handleUpload = (f) => {
    setFile(f);
    reset();
  };

  const handleColorize = async () => {
    if (!file) return;
    await colorize(file, selectedFamily.l1, selectedFamily.gan);
  };

  const handleUncertainty = async () => {
    if (!file) return;
    await getUncertaintyMap(file);
  };

  return (
    <div className="max-w-6xl mx-auto px-4 py-8 space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Upload & Colorize</h1>
        <p className="text-muted-foreground text-sm mt-1">
          Upload an image, pick a model family, and compare L1 vs GAN output.
        </p>
      </div>

      <ImageUploader onUpload={handleUpload} disabled={loading} />

      {file && (
        <Tabs
          value={activeTab}
          onValueChange={(v) => {
            setActiveTab(v);
            reset();
          }}
        >
          <TabsList>
            <TabsTrigger value="colorize">Colorize</TabsTrigger>
            <TabsTrigger value="uncertainty">Uncertainty</TabsTrigger>
          </TabsList>

          <TabsContent value="colorize" className="space-y-4 pt-4">
            <div className="flex items-center gap-4 flex-wrap">
              <select
                value={selectedFamily.label}
                onChange={(e) => {
                  const family = MODEL_FAMILIES.find(
                    (f) => f.label === e.target.value,
                  );
                  setSelectedFamily(family);
                  reset();
                }}
                className="border border-input rounded-md px-3 py-2 text-sm bg-background"
              >
                {MODEL_FAMILIES.map((f) => (
                  <option key={f.label} value={f.label}>
                    {f.label}
                  </option>
                ))}
              </select>
              <Button onClick={handleColorize} disabled={loading}>
                {loading ? "Colorizing..." : "Colorize Image"}
              </Button>
            </div>

            {result && (
              <div className="grid grid-cols-3 gap-4">
                <ImageCard
                  title="Grayscale Input"
                  src={result.grayscale}
                  badge="Input"
                />
                <ImageCard title="L1 Output" src={result.l1} badge="L1" />
                <ImageCard title="GAN Output" src={result.gan} badge="GAN" />
              </div>
            )}
          </TabsContent>

          <TabsContent value="uncertainty" className="space-y-4 pt-4">
            <Button onClick={handleUncertainty} disabled={loading}>
              {loading ? "Analyzing..." : "Show Uncertainty Map"}
            </Button>
            {result && (
              <div className="grid grid-cols-2 gap-4">
                <ImageCard
                  title="Colorized Output"
                  src={result.colorized}
                  badge="Best Model"
                />
                <ImageCard
                  title="Uncertainty Heatmap"
                  src={result.heatmap}
                  badge="Uncertainty"
                />
              </div>
            )}
          </TabsContent>
        </Tabs>
      )}

      {error && <p className="text-destructive text-sm">{error}</p>}
    </div>
  );
}
