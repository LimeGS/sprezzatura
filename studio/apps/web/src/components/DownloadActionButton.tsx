import { useState } from "react";
import { Download, Loader2 } from "lucide-react";
import { Button, ErrorNotice } from "../ui";

export function DownloadActionButton({
  onDownload,
  label = "Download",
  loadingLabel = "Downloading…",
  variant = "ghost",
  size = "sm",
  disabled = false,
  className = "",
}: {
  onDownload: () => Promise<void>;
  label?: string;
  loadingLabel?: string;
  variant?: "primary" | "subtle" | "ghost" | "danger";
  size?: "sm" | "md";
  disabled?: boolean;
  className?: string;
}) {
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const handleDownload = async () => {
    if (downloading || disabled) return;
    setDownloading(true);
    setError(null);
    try {
      await onDownload();
    } catch (reason) {
      setError(reason);
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="flex flex-col items-start gap-2">
      <Button
        size={size}
        variant={variant}
        disabled={disabled || downloading}
        aria-busy={downloading || undefined}
        className={className}
        onClick={() => void handleDownload()}
      >
        {downloading ? <Loader2 className="animate-spin" aria-hidden="true" /> : <Download aria-hidden="true" />}
        {downloading ? loadingLabel : label}
      </Button>
      {error ? <ErrorNotice error={error} onRetry={() => void handleDownload()} /> : null}
    </div>
  );
}
