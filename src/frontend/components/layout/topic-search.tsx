"use client";

import * as React from "react";
import Link from "next/link";
import { Input } from "@/frontend/components/ui/input";
import { topics } from "@/shared/topics-data";

export function TopicSearch({ onNavigate }: { onNavigate?: () => void }) {
  const [query, setQuery] = React.useState("");
  const q = query.trim().toLowerCase();
  const results =
    q.length < 2
      ? []
      : topics
          .flatMap((t) => t.subtopics.map((s) => ({ t, s })))
          .filter(({ t, s }) => `${t.title} ${s.title}`.toLowerCase().includes(q))
          .slice(0, 8);

  return (
    <div>
      <Input type="search" aria-label="Search topics" placeholder="Search topics" value={query} onChange={(e) => setQuery(e.target.value)} />
      {results.map(({ t, s }) => (
        <Link key={`${t.id}/${s.id}`} href={`/learn/${t.id}/${s.slug}`} onClick={() => { setQuery(""); onNavigate?.(); }} className="mt-1 block rounded-xl px-3 py-2 hover:bg-accent">
          <span className="block text-sm font-extrabold">{s.title}</span>
          <span className="meta-label">{t.title}</span>
        </Link>
      ))}
    </div>
  );
}
