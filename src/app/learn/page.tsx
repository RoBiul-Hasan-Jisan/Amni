"use client";

import React from "react";
import { Book, type CardColor } from "@/frontend/components/study/book";
import { Mascot } from "@/frontend/components/study/mascot";
import { topics } from "@/shared/topics-data";
import { useProgress } from "@/frontend/components/learn/progress-tracker";

const COLORS: CardColor[] = ["orange", "sky", "leaf", "grape", "bubblegum", "sun"];

export default function LearnPage() {
  const { getTopicProgress } = useProgress();
  return (
    <div className="mx-auto max-w-5xl p-5 lg:p-8">
      <div className="mb-8 flex items-center justify-between gap-4">
        <div>
          <h1 className="text-4xl">What shall we learn?</h1>
          <p className="mt-2 max-w-md text-muted-foreground">Pick a book. Your bar on each one fills as you finish lessons.</p>
        </div>
        <Mascot cycle={["wave", "juggle", "run"]} size={180} priority className="max-sm:h-28! max-sm:w-28!" />
      </div>

      <h2 className="mb-3 w-fit rounded-full bg-white/85 px-4 py-1.5 text-xl">Your bookshelf</h2>
      <ul className="shelf grid grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] sm:grid-cols-[repeat(auto-fill,minmax(10.5rem,1fr))]">
        {topics.map((topic, i) => (
          <li key={topic.id} className="shelf-slot">
            <Book
              href={`/learn/${topic.id}/${topic.subtopics[0]?.slug}`}
              color={COLORS[i % COLORS.length]}
              subject={`Module ${i + 1}`}
              title={topic.title}
              note={`${topic.subtopics.length} lessons`}
              progress={getTopicProgress(topic.id) / 100}
            />
          </li>
        ))}
      </ul>
    </div>
  );
}