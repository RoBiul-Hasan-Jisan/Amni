export type Proc = { at: number; burst: number; pri: number };
export type Algo = "FCFS" | "SJF" | "SRTF" | "Priority" | "Round robin";

// One entry per time unit: the running process index, or -1 when idle.
export function schedule(ps: Proc[], algo: Algo, quantum: number): number[] {
  const left = ps.map((p) => p.burst), line: number[] = [], q: number[] = [];
  let cur = -1, used = 0;
  for (let t = 0; left.some((l) => l > 0); t++) {
    ps.forEach((p, i) => p.at === t && q.push(i));
    if (cur >= 0 && left[cur] > 0 && (algo === "SRTF" || (algo === "Round robin" && used >= quantum))) { q.push(cur); cur = -1; }
    if (cur < 0 || left[cur] === 0) {
      const key = algo === "SJF" || algo === "SRTF" ? (i: number) => left[i] : algo === "Priority" ? (i: number) => ps[i].pri : null;
      if (key) q.sort((a, b) => key(a) - key(b) || ps[a].at - ps[b].at);
      cur = q.shift() ?? -1; used = 0;
    }
    line.push(cur);
    if (cur >= 0) { left[cur]--; used++; }
  }
  return line;
}

export function banker(alloc: number[][], need: number[][], available: number[]) {
  const work = [...available], done = alloc.map(() => false), order: { p: number; work: number[] }[] = [];
  for (let found = true; found; ) {
    found = false;
    need.forEach((n, p) => {
      if (!done[p] && n.every((x, r) => x <= work[r])) {
        alloc[p].forEach((a, r) => (work[r] += a));
        done[p] = found = true;
        order.push({ p, work: [...work] });
      }
    });
  }
  return { safe: done.every(Boolean), order };
}

export function allocate(blocks: number[], requests: number[], fit: "First" | "Best" | "Worst") {
  const free = [...blocks];
  const placed = requests.map((size) => {
    const ok = free.map((f, i) => i).filter((i) => free[i] >= size);
    if (fit !== "First") ok.sort((a, b) => (fit === "Best" ? free[a] - free[b] : free[b] - free[a]));
    const i = ok[0] ?? -1;
    if (i >= 0) free[i] -= size;
    return i;
  });
  return { placed, free };
}

export function replacePages(refs: number[], size: number, algo: "FIFO" | "LRU" | "Optimal") {
  const frames: number[] = [], loaded = new Map<number, number>(), used = new Map<number, number>();
  return refs.map((page, t) => {
    const fault = !frames.includes(page);
    if (fault) {
      if (frames.length < size) frames.push(page);
      else {
        const next = (p: number) => { const n = refs.indexOf(p, t + 1); return n < 0 ? Infinity : n; };
        const score = (p: number) => (algo === "FIFO" ? loaded.get(p)! : algo === "LRU" ? used.get(p)! : -next(p));
        const victim = frames.reduce((a, b) => (score(b) < score(a) ? b : a));
        frames[frames.indexOf(victim)] = page;
      }
      loaded.set(page, t);
    }
    used.set(page, t);
    return { page, fault, frames: [...frames] };
  });
}
