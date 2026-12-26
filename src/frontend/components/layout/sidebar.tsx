"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  ChevronDown,
  ChevronRight,
  Layers,
  Cpu,
  Code,
  Box,
  Database,
  Globe,
  Layout,
  Settings,
  Shield,
  Brain,
  X,
} from "lucide-react";
import { useSession } from "next-auth/react";

<<<<<<< HEAD:src/frontend/components/layout/sidebar.tsx
import { cn } from "@/shared/utils";
import { topics, Topic } from "@/shared/topics-data";
import { Button } from "@/frontend/components/ui/button";
import { Art, type ArtName } from "@/frontend/components/study/art";
import { Logo } from "@/frontend/components/study/logo";
import { TopicSearch } from "@/frontend/components/layout/topic-search";
=======
import { cn } from "@/lib/utils";
import { topics, Topic } from "@/lib/topics-data";
import { Button } from "@/components/ui/button";
import { Art, type ArtName } from "@/components/study/art";
import { Logo } from "@/components/study/logo";
import { TopicSearch } from "@/components/layout/topic-search";
>>>>>>> 385e01564d52ed49a9f5b4e16f07c5e185c050d9:F/src/components/layout/sidebar.tsx

export const NAV: { href: string; label: string; art: ArtName }[] = [
  { href: "/", label: "Home", art: "home" },
  { href: "/learn", label: "Learn", art: "map" },
<<<<<<< HEAD:src/frontend/components/layout/sidebar.tsx
  { href: "/pathway", label: "AI Engineer", art: "medal" },
  { href: "/billing", label: "Pro", art: "shield" },
=======
>>>>>>> 385e01564d52ed49a9f5b4e16f07c5e185c050d9:F/src/components/layout/sidebar.tsx
  { href: "/dashboard", label: "Progress", art: "medal" },
];

const iconMap: Record<string, React.ReactNode> = {
  layers: <Layers className="h-4 w-4" />,
  cpu: <Cpu className="h-4 w-4" />,
  code: <Code className="h-4 w-4" />,
  box: <Box className="h-4 w-4" />,
  database: <Database className="h-4 w-4" />,
  globe: <Globe className="h-4 w-4" />,
  layout: <Layout className="h-4 w-4" />,
  settings: <Settings className="h-4 w-4" />,
  shield: <Shield className="h-4 w-4" />,
  brain: <Brain className="h-4 w-4" />,
};

interface SidebarProps {
  className?: string;
  onNavigate?: () => void;
  isMobileOpen?: boolean;
  onMobileClose?: () => void;
}

export function Sidebar({
  className,
  onNavigate,
  isMobileOpen = false,
  onMobileClose,
}: SidebarProps) {
  const pathname = usePathname();
  const { status } = useSession();

  const [expandedTopics, setExpandedTopics] = React.useState<string[]>(() => {
    const currentTopic = topics.find((topic) =>
      pathname.includes(`/learn/${topic.id}`)
    );

    return currentTopic ? [currentTopic.id] : [];
  });

  // AUTO OPEN CURRENT TOPIC
  React.useEffect(() => {
    const currentTopic = topics.find((topic) =>
      pathname.includes(`/learn/${topic.id}`)
    );

    if (
      currentTopic &&
      !expandedTopics.includes(currentTopic.id)
    ) {
      setExpandedTopics((prev) => [...prev, currentTopic.id]);
    }
  }, [pathname]);

  // LOCK BODY SCROLL
  React.useEffect(() => {
    if (isMobileOpen) {
      document.body.style.overflow = "hidden";
    } else {
      document.body.style.overflow = "";
    }

    return () => {
      document.body.style.overflow = "";
    };
  }, [isMobileOpen]);

  const toggleTopic = (
    topicId: string,
    e?: React.MouseEvent
  ) => {
    e?.preventDefault();
    e?.stopPropagation();

    setExpandedTopics((prev) =>
      prev.includes(topicId)
        ? prev.filter((id) => id !== topicId)
        : [...prev, topicId]
    );
  };

  const handleNavigate = () => {
    onNavigate?.();
    onMobileClose?.();
  };

  return (
    <>
      {/* SIDEBAR */}
      <aside
        className={cn(
          "fixed top-0 left-0 z-50 h-dvh w-72 shrink-0",
          "bg-white/95 lg:bg-white/85 backdrop-blur-md",
          "overflow-y-auto",
          "transition-transform duration-300 ease-in-out",
          "lg:sticky lg:translate-x-0",
          isMobileOpen
            ? "translate-x-0"
            : "-translate-x-full",
          className
        )}
      >
        <div className="p-4">

          {/* MOBILE CLOSE BUTTON */}
          <div className="flex justify-end mb-4 lg:hidden">
            <Button
              variant="ghost"
              size="icon"
              onClick={onMobileClose}
              className="h-9 w-9"
            >
              <X className="h-5 w-5" />
            </Button>
          </div>

          <div className="space-y-6">
            <div className="hidden lg:block"><Logo /></div>
            <TopicSearch onNavigate={handleNavigate} />
            <nav aria-label="Main" className="flex flex-col gap-1.5">
              {NAV.filter((n) => n.href !== "/dashboard" || status === "authenticated").concat(status === "authenticated" ? [] : [{ href: "/sign-in", label: "Sign in", art: "shield" as const }]).map((n) => (
                <Link key={n.href} href={n.href} onClick={handleNavigate} aria-current={pathname === n.href ? "page" : undefined}
                  className={cn("group flex min-h-13 items-center gap-3 rounded-2xl px-2.5 font-extrabold transition active:scale-[0.97]", pathname === n.href ? "bg-accent text-accent-foreground" : "hover:bg-accent")}>
                  <Art name={n.art} size={38} className="transition group-hover:-rotate-6 group-hover:scale-110" />
                  {n.label}
                </Link>
              ))}
            </nav>

            {/* TOPICS */}
            <div>
              <h3 className="meta-label px-3 mb-2">Curriculum</h3>

              <div className="space-y-1">

                {topics.map((topic) => (
                  <TopicItem
                    key={topic.id}
                    topic={topic}
                    pathname={pathname}
                    isExpanded={expandedTopics.includes(topic.id)}
                    onToggle={(e) =>
                      toggleTopic(topic.id, e)
                    }
                    onNavigate={handleNavigate}
                  />
                ))}

              </div>
            </div>

          </div>
        </div>
      </aside>
    </>
  );
}

/* ========================================
   TOPIC ITEM
======================================== */

function TopicItem({
  topic,
  pathname,
  isExpanded,
  onToggle,
  onNavigate,
}: {
  topic: Topic;
  pathname: string;
  isExpanded: boolean;
  onToggle: (e: React.MouseEvent) => void;
  onNavigate?: () => void;
}) {
  const isActive = pathname.includes(`/learn/${topic.id}`);

  return (
    <div className="space-y-1">

      {/* TOPIC BUTTON */}
      <button
        onClick={onToggle}
        className={cn(
          "flex w-full items-center gap-3 rounded-xl px-3 py-2 text-sm transition-all",
          isActive
            ? "bg-muted text-foreground font-medium"
            : "text-muted-foreground hover:bg-muted hover:text-foreground"
        )}
      >
        {iconMap[topic.icon] || (
          <Layers className="h-4 w-4" />
        )}

        <span className="flex-1 text-left">
          {topic.title}
        </span>

        {isExpanded ? (
          <ChevronDown className="h-4 w-4 shrink-0" />
        ) : (
          <ChevronRight className="h-4 w-4 shrink-0" />
        )}
      </button>

      {/* SUBTOPICS */}
      <div
        className={cn(
          "overflow-hidden transition-all duration-300",
          isExpanded
            ? "max-h-[1000px] opacity-100"
            : "max-h-0 opacity-0"
        )}
      >
        <div className="ml-6 border-l pl-3 space-y-1 py-1">

          {topic.subtopics.map((subtopic) => {
            const href = `/learn/${topic.id}/${subtopic.slug}`;

            const active = pathname === href;

            return (
              <Link
                key={subtopic.id}
                href={href}
                onClick={onNavigate}
                className={cn(
                  "block rounded-xl px-3 py-1.5 text-sm transition-all",
                  active
                    ? "bg-primary text-primary-foreground"
                    : "text-muted-foreground hover:bg-muted hover:text-foreground"
                )}
              >
                {subtopic.title}
              </Link>
            );
          })}

        </div>
      </div>
    </div>
  );
}
