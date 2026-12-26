import { notFound } from "next/navigation";
import { collections } from "@/backend/lib/db";
import { PassportView } from "@/frontend/components/passport-view";

export const dynamic = "force-dynamic";
export const metadata = { robots: { index: false } };

export default async function Page({ params }: { params: Promise<{ shareId: string }> }) {
  const { shareId } = await params;
  const p = await (await collections()).passports.findOne({ shareId });
  if (!p?.isPublic) notFound();
  return <main className="mx-auto max-w-3xl p-5 lg:p-8"><PassportView userId={p._id} /></main>;
}
