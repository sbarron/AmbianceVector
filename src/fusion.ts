import { compare, type SearchResult } from './top-k.js';

export interface FusionOptions {
  /** Add this to each one-based rank before taking its reciprocal. Defaults to 60. */
  rankConstant?: number;
  /** Maximum number of results. Defaults to all unique IDs. */
  limit?: number;
}

/** Merge best-first ID lists by reciprocal rank, breaking equal scores by ID. */
export function fuseRankings(
  rankings: readonly (readonly string[])[],
  { rankConstant = 60, limit }: FusionOptions = {},
): SearchResult[] {
  if (!Number.isFinite(rankConstant) || rankConstant < 0)
    throw new RangeError('Expected a finite nonnegative rank constant');
  if (limit !== undefined && (!Number.isSafeInteger(limit) || limit < 1))
    throw new RangeError('Expected a positive limit');

  const scores = new Map<string, number>();
  for (const ranking of rankings) {
    const seen = new Set<string>();
    for (const [position, id] of ranking.entries()) {
      if (seen.has(id)) continue;
      seen.add(id);
      scores.set(id, (scores.get(id) ?? 0) + 1 / (rankConstant + position + 1));
    }
  }
  return Array.from(scores, ([id, score]) => ({ id, score }))
    .sort(compare)
    .slice(0, limit);
}
