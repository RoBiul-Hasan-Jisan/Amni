import Link from "next/link";
import { redirect } from "next/navigation";
import { auth } from "@/backend/lib/auth";
import { collections } from "@/backend/lib/db";
import { PassportView } from "@/frontend/components/passport-view";
import { ShareToggle } from "@/frontend/components/pathway-forms";

export default async function Page() {
  const userId = (await auth())?.user?.id;
  if (!userId) redirect("/sign-in");
  const p = await (await collections()).passports.findOne({ _id: userId });
  return (
    <div className="mx-auto max-w-3xl space-y-4 p-5 lg:p-8">
      <h1 className="text-4xl">Skill Passport</h1>
      <PassportView userId={userId} />
      <p>{p?.isPublic ? <>Anyone with <Link className="underline" href={`/p/${p.shareId}`}>this link</Link> can see it.</> : "Only you can see it."}</p>
      <ShareToggle isPublic={!!p?.isPublic} />
    </div>
  );
}
