import { NextResponse } from "next/server";
import { auth } from "@/backend/lib/auth";
import { collections, newId } from "@/backend/lib/db";
import { BANK } from "@/backend/lib/question-bank";

type Ctx = { params: Promise<{ stage: string }> };
const fail = (error: string, status: number) => NextResponse.json({ error }, { status });

export async function GET(_: Request, { params }: Ctx) {
  const { stage } = await params;
  if (!(await auth())?.user?.id) return fail("Sign in to take this test.", 401);
  if (!Object.hasOwn(BANK, stage)) return fail("Unknown test.", 404);
  return NextResponse.json({ questions: BANK[stage].map(([q, options]) => ({ q, options })) });
}

export async function POST(req: Request, { params }: Ctx) {
  const { stage } = await params;
  const userId = (await auth())?.user?.id;
  if (!userId) return fail("Sign in to take this test.", 401);
  if (!Object.hasOwn(BANK, stage)) return fail("Unknown test.", 404);
  const answers = (await req.json().catch(() => null))?.answers;
  const bank = BANK[stage];
  if (!Array.isArray(answers) || answers.length !== bank.length) return fail("Answer every question.", 400);
  const since = new Date(Date.now() - 86_400_000);
  const { assessments } = await collections();
  if ((await assessments.countDocuments({ userId, stageId: stage, createdAt: { $gte: since } })) >= 3)
    return fail("You have used 3 attempts in 24 hours. Review the lessons and try again tomorrow.", 429);
  const correct = bank.filter((q, i) => q[2] === answers[i]).length;
  const passed = correct / bank.length >= 0.8;
  await assessments.insertOne({ _id: newId(), userId, stageId: stage, correct, total: bank.length, passed, createdAt: new Date() });
  return NextResponse.json({ correct, total: bank.length, passed });
}
