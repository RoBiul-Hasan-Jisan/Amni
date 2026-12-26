import { redirect } from "next/navigation";
import Link from "next/link";
import { ArrowRight } from "lucide-react";

<<<<<<< HEAD:src/app/dashboard/page.tsx
import { auth } from "@/backend/lib/auth";
import { collections, type QuizAttempt } from "@/backend/lib/db";
import { AppShell } from "@/frontend/components/layout/shell";
import { ProgressOverview } from "@/frontend/components/learn/progress-tracker";
import { SignOutButton } from "@/frontend/components/layout/sign-out-button";
import { Mascot } from "@/frontend/components/study/mascot";
import { topics } from "@/shared/topics-data";
=======
import { auth } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { AppShell } from "@/components/layout/shell";
import { ProgressOverview } from "@/components/learn/progress-tracker";
import { SignOutButton } from "@/components/layout/sign-out-button";
import { Mascot } from "@/components/study/mascot";
import { topics } from "@/lib/topics-data";
>>>>>>> 385e01564d52ed49a9f5b4e16f07c5e185c050d9:F/src/app/dashboard/page.tsx

export const metadata = { title: "Your dashboard" };

export default async function DashboardPage() {
  const session = await auth();
  if (!session?.user) {
    redirect("/sign-in?callbackUrl=/dashboard");
  }

  const c = await collections();
  const userId = session.user.id;
  const [completedCount, recentAttempts] = await Promise.all([
    c.progress.countDocuments({ userId, completed: true }),
    c.quizAttempts.find({ userId }).sort({ createdAt: -1 }).limit(5).toArray(),
  ]);

  const totalLessons = topics.reduce((acc, t) => acc + t.subtopics.length, 0);

  return (
    <AppShell>

      <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 lg:px-8">
        <div className="mb-8 flex flex-wrap items-center justify-between gap-4">
          <Mascot cycle={["trophy", "jump"]} size={140} />
          <div>
            <p className="meta-label mb-1">signed in as {session.user.email}</p>
            <h1 className="font-[family-name:var(--font-space-grotesk)] text-3xl font-semibold text-foreground">
              Welcome back{session.user.name ? `, ${session.user.name.split(" ")[0]}` : ""}
            </h1>
          </div>
          <SignOutButton />
        </div>

        <div className="mb-10 grid grid-cols-2 gap-4 sm:grid-cols-4">
          <Stat label="Lessons done" value={`${completedCount}/${totalLessons}`} />
          <Stat label="Modules" value={String(topics.length)} />
          <Stat label="Quiz attempts" value={String(recentAttempts.length > 0 ? recentAttempts.length : 0)} />
          <Stat
            label="Best recent score"
            value={
              recentAttempts.length
                ? `${Math.round(
                    Math.max(...recentAttempts.map((a: QuizAttempt) => (a.score / a.total) * 100))
                  )}%`
                : "—"
            }
          />
        </div>

        <ProgressOverview />

        {recentAttempts.length > 0 && (
          <div className="mt-8 rounded-3xl bg-card shadow-[0_8px_24px_rgb(44_32_120/0.1)] p-6">
            <h2 className="mb-4 text-lg font-semibold text-foreground">Recent quiz attempts</h2>
            <ul className="divide-y divide-border">
              {recentAttempts.map((attempt: QuizAttempt) => (
                <li key={attempt._id} className="flex items-center justify-between py-3 text-sm">
                  <span className="text-foreground">
                    {attempt.topicId} / {attempt.subtopicId}
                  </span>
                  <span className="meta-label">
                    {Math.round((attempt.score / attempt.total) * 100)}%
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}

        <Link
          href="/learn"
          className="mt-8 inline-flex items-center gap-2 text-sm font-medium text-primary hover:underline"
        >
          Continue browsing the curriculum
          <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
    </AppShell>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-3xl bg-card shadow-[0_8px_24px_rgb(44_32_120/0.1)] p-4">
      <div className="font-[family-name:var(--font-space-grotesk)] text-2xl font-semibold text-foreground">
        {value}
      </div>
      <div className="mt-1 text-xs text-muted-foreground">{label}</div>
    </div>
  );
}
