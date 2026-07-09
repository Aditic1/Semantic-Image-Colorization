import { useState, useRef } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";

export function ImageUploader({ onUpload, disabled }) {
  const [preview, setPreview] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef(null);

  const handleFile = (file) => {
    if (!file || !file.type.startsWith("image/")) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    onUpload(file);
  };

  const handleChange = (e) => {
    handleFile(e.target.files[0]);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    handleFile(e.dataTransfer.files[0]);
  };

  return (
    <Card
      className={`border-2 border-dashed transition-colors cursor-pointer
        ${dragOver ? "border-primary bg-primary/5" : "border-muted-foreground/25"}
        ${disabled ? "opacity-50 pointer-events-none" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current?.click()}
    >
      <CardContent className="flex flex-col items-center justify-center py-12 gap-4">
        {preview ? (
          <img
            src={preview}
            alt="Upload preview"
            className="max-h-48 max-w-full rounded-md object-contain"
          />
        ) : (
          <div className="text-center">
            <p className="text-muted-foreground text-sm">
              Drag & drop an image here
            </p>
            <p className="text-muted-foreground text-xs mt-1">
              or click to browse
            </p>
          </div>
        )}
        <Button variant="outline" size="sm" disabled={disabled}>
          {preview ? "Change Image" : "Select Image"}
        </Button>
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={handleChange}
        />
      </CardContent>
    </Card>
  );
}
