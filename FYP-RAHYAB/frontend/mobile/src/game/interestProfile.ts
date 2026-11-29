import type { GameHost, JsonObject } from './contract.ts';

export const RIASEC_TYPES = ['R', 'I', 'A', 'S', 'E', 'C'] as const;
export type RiasecType = (typeof RIASEC_TYPES)[number];
export type RiasecScores = Record<RiasecType, number>;
export type ProfileSource = 'valley-explorer' | 'apna-mela';

export function emitInterestProfile(
  host: GameHost,
  source: ProfileSource,
  scoringVersion: string,
  available: boolean,
  scores: RiasecScores,
): void {
  const data: JsonObject = { source, scoring_version: scoringVersion, available };
  for (const type of RIASEC_TYPES) {
    const score = scores[type];
    if (!Number.isFinite(score) || score < 0 || score > 100) {
      throw new Error(`Invalid ${source} RIASEC score for ${type}`);
    }
    data[type] = score;
  }
  host.emit({ type: 'interest_profile', data });
}
