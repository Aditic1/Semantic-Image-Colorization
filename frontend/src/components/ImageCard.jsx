import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export function ImageCard({ title, src, badge }) {
  return (
    <Card className="overflow-hidden">
      <CardContent className="p-0">
        <div className="relative">
          {badge && (
            <Badge className="absolute top-2 left-2 z-10">{badge}</Badge>
          )}
          {src ? (
            <img
              src={`data:image/png;base64,${src}`}
              alt={title}
              className="w-full object-contain"
            />
          ) : (
            <div className="w-full h-64 bg-muted flex items-center justify-center">
              <span className="text-muted-foreground text-sm">No image</span>
            </div>
          )}
        </div>
        {title && (
          <div className="p-3 border-t">
            <p className="text-sm font-medium text-center">{title}</p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
