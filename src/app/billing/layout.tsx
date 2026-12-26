import { AppShell } from "@/frontend/components/layout/shell";

export default function LearnLayout({ children }: { children: React.ReactNode }) {
  return <AppShell>{children}</AppShell>;
}
