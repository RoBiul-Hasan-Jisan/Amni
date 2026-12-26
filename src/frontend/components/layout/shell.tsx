"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useSession } from "next-auth/react";
import { Menu } from "lucide-react";
<<<<<<< HEAD:src/frontend/components/layout/shell.tsx
import { NAV, Sidebar } from "@/frontend/components/layout/sidebar";
import { Art } from "@/frontend/components/study/art";
import { Logo } from "@/frontend/components/study/logo";
import { Scene } from "@/frontend/components/study/scene";
import { cn } from "@/shared/utils";
=======
import { NAV, Sidebar } from "@/components/layout/sidebar";
import { Art } from "@/components/study/art";
import { Logo } from "@/components/study/logo";
import { Scene } from "@/components/study/scene";
import { cn } from "@/lib/utils";
>>>>>>> 385e01564d52ed49a9f5b4e16f07c5e185c050d9:F/src/components/layout/shell.tsx

/** Side menu on desktop; top bar, drawer and floating tab bar on phones. */
export function AppShell({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = React.useState(false);
  const path = usePathname();
  const { status } = useSession();
  const inLesson = path.split("/").length > 2;
  const tabs = [...NAV.slice(0, 2), status === "authenticated" ? NAV[2] : { href: "/sign-in", label: "Sign in", art: "shield" as const }];

  return (
    <div className="flex min-h-dvh">
      <Scene name={inLesson ? "sky" : "meadow"} />
      {open && <button aria-label="Close menu" className="fixed inset-0 z-[49] bg-black/30 lg:hidden" onClick={() => setOpen(false)} />}
      <Sidebar isMobileOpen={open} onMobileClose={() => setOpen(false)} onNavigate={() => setOpen(false)} />
      <div className="min-w-0 flex-1">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between bg-white/85 px-4 backdrop-blur-md lg:hidden">
          <Logo size={34} />
          <button aria-label="Open menu" onClick={() => setOpen(true)} className="flex h-11 w-11 items-center justify-center rounded-full hover:bg-accent">
            <Menu />
          </button>
        </header>
        <main className="pb-28 lg:pb-0">{children}</main>
      </div>
      <nav aria-label="Tabs" className="fixed inset-x-3 bottom-3 z-40 mx-auto flex h-16 max-w-md items-center rounded-full bg-white/95 shadow-xl lg:hidden">
        {tabs.map((n) => (
          <Link key={n.href} href={n.href} className={cn("flex flex-1 flex-col items-center text-xs font-bold", path === n.href ? "text-primary" : "text-muted-foreground")}>
            <Art name={n.art} size={32} />
            {n.label}
          </Link>
        ))}
      </nav>
    </div>
  );
}
