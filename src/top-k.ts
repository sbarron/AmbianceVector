export interface SearchResult {
  readonly id: string;
  readonly score: number;
}

export function compare(a: SearchResult, b: SearchResult): number {
  return b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
}

/** Worst retained candidate at the root. Memory grows with k, never the corpus. */
export class TopK {
  private readonly heap: SearchResult[] = [];

  constructor(private readonly limit: number) {}

  offer(id: string, score: number): void {
    const h = this.heap;
    if (h.length < this.limit) {
      const entry = { id, score };
      let i = h.length;
      while (i > 0) {
        const parent = (i - 1) >>> 1;
        if (compare(h[parent], entry) >= 0) break;
        h[i] = h[parent];
        i = parent;
      }
      h[i] = entry;
      return;
    }
    if (h[0].score > score || (h[0].score === score && h[0].id <= id)) return;
    const entry = { id, score };
    let i = 0;
    while (i * 2 + 1 < h.length) {
      let child = i * 2 + 1;
      if (child + 1 < h.length && compare(h[child + 1], h[child]) > 0) child++;
      if (compare(h[child], entry) <= 0) break;
      h[i] = h[child];
      i = child;
    }
    h[i] = entry;
  }

  get threshold(): number {
    return this.heap.length < this.limit ? -Infinity : this.heap[0].score;
  }

  finish(): SearchResult[] {
    return this.heap.sort(compare);
  }
}
