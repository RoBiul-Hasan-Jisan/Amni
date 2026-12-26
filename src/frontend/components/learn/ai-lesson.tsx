import { CodeBlock } from "@/frontend/components/learn/code-block";
import { Quiz } from "@/frontend/components/learn/quiz";
import type { AiLesson } from "@/shared/ai-lessons";

export function AiLessonBody({ lesson }: { lesson: AiLesson }) {
  const [question, options, correctAnswer, explanation] = lesson.q;
  return (
    <div className="space-y-6">
      <ul className="list-disc space-y-3 pl-5">{lesson.points.map((p) => <li key={p}>{p}</li>)}</ul>
      <CodeBlock code={lesson.code} language={lesson.code.startsWith("# Dockerfile") ? "dockerfile" : "python"} />
      <section><h2 className="mb-2 text-xl">Try it</h2><p>{lesson.task}</p></section>
      <Quiz key={lesson.title} title="Quick check" questions={[{ id: 1, question, options, correctAnswer, explanation }]} />
    </div>
  );
}
