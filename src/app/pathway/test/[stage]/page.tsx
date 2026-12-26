import { Test } from "@/frontend/components/pathway-forms";
export default async function Page({ params }: { params: Promise<{ stage: string }> }) {
  const { stage } = await params;
  return <div className="mx-auto max-w-2xl p-5 lg:p-8"><h1 className="mb-6 text-3xl">{stage === "baseline" ? "Baseline check" : "Stage test"}</h1><Test stage={stage} /></div>;
}
