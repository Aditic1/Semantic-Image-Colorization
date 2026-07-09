import { useState } from "react";
import { TooltipProvider } from "@/components/ui/tooltip";
import { Separator } from "@/components/ui/separator";
import { DemoPage } from "@/pages/DemoPage";
import { UploadPage } from "@/pages/UploadPage";
import { GridPage } from "@/pages/GridPage";

export default function App() {
  const [page, setPage] = useState("demo");

  const navBtn = (id, label) => (
    <button
      onClick={() => setPage(id)}
      className={`text-sm px-3 py-1.5 rounded-md transition-colors
        ${
          page === id
            ? "bg-primary text-primary-foreground"
            : "text-muted-foreground hover:text-foreground hover:bg-muted"
        }`}
    >
      {label}
    </button>
  );

  return (
    <TooltipProvider>
      <div className="min-h-screen bg-background text-foreground">
        <header className="border-b px-6 py-4 flex items-center justify-between">
          <div>
            <h1 className="text-lg font-semibold tracking-tight">
              Semantic Image Colorizer
            </h1>
            <p className="text-xs text-muted-foreground">
              GAN + Uncertainty Awareness + Diffusion
            </p>
          </div>
          <nav className="flex gap-2">
            {navBtn("demo", "Demo")}
            {navBtn("upload", "Upload")}
            {navBtn("grid", "Analysis")}
          </nav>
        </header>

        <Separator />

        <main>
          {page === "demo" && <DemoPage />}
          {page === "upload" && <UploadPage />}
          {page === "grid" && <GridPage />}
        </main>
      </div>
    </TooltipProvider>
  );
}
