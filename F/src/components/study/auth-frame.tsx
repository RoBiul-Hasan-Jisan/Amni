import type { ReactNode } from "react";
import { Logo } from "./logo";
import { Mascot, type Pose } from "./mascot";
import { Scene } from "./scene";

export function AuthFrame({ pose, greeting, children }: { pose: Pose; greeting: string; children: ReactNode }) {
  return (
    <div className="flex min-h-dvh flex-col p-5 sm:px-8">
      <Scene name="room" />
      <span className="w-fit rounded-full bg-white/90 py-1.5 pl-2 pr-4"><Logo size={36} /></span>
      <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col items-center justify-center gap-4 py-6 lg:flex-row lg:gap-16">
        <div className="flex flex-col items-center text-center">
          <Mascot pose={pose} size={320} priority className="max-lg:h-40! max-lg:w-40!" />
          <p className="mt-2 hidden max-w-sm text-3xl font-extrabold lg:block">{greeting}</p>
        </div>
        <div className="w-full max-w-md rounded-3xl bg-white/95 p-6 shadow-xl sm:p-8">{children}</div>
      </main>
    </div>
  );
}
