// Public Vesuvius catalog snapshot (metadata.json, 2026-11-09), limited to
// masked S3 scans whose native spacing fits Qual V2 (8.64–9.6 µm).
// shortcut: static snapshot, refresh when the public catalog changes.
import scans from "../../../services/api/studio_api/public_scans.json";
export interface PublicScan {
  scroll: string;
  scan: string;
  volume: string;
  voxel_um: number;
  note?: string;
}

export const PUBLIC_SCANS: PublicScan[] = scans;

export function publicScanKey(scan: PublicScan): string {
  return `p:${scan.scroll}:${scan.scan}`;
}

export function publicScanUrl(scan: PublicScan): string {
  return `https://vesuvius-challenge-open-data.s3.amazonaws.com/${scan.scroll}/volumes/${scan.volume}`;
}
