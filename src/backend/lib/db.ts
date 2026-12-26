import { randomUUID } from "crypto";
import { MongoClient, type Db } from "mongodb";

type Doc = { _id: string };
type Lesson = Doc & { userId: string; topicId: string; subtopicId: string };
export type User = Doc & { firebaseUid: string; email: string; name: string | null; image: string | null };
export type Progress = Lesson & { completed: boolean; updatedAt: Date };
export type QuizAttempt = Lesson & { score: number; total: number; createdAt: Date };
export type Attempt = Doc & { userId: string; stageId: string; correct: number; total: number; passed: boolean; createdAt: Date };
export type Project = Doc & { userId: string; projectId: string; url: string; selfCheck: string; status: string; feedback: string | null };
export type Passport = Doc & { shareId: string; isPublic: boolean }; // _id is the user ID
export type Payment = Doc & {
  userId: string; reference: string; amountBdt: number; status: string; paidUntil?: Date; createdAt: Date;
  events: { type: string; actorId: string; at: Date }[]; // append only
};

export const newId = () => randomUUID();

async function connect(): Promise<Db> {
  const db = (await new MongoClient(process.env.DATABASE_URL!).connect()).db();
  const unique = { unique: true };
  await Promise.all([
    db.collection("users").createIndex({ firebaseUid: 1 }, unique),
    db.collection("users").createIndex({ email: 1 }, unique),
    db.collection("progress").createIndex({ userId: 1, topicId: 1, subtopicId: 1 }, unique),
    db.collection("bookmarks").createIndex({ userId: 1, topicId: 1, subtopicId: 1 }, unique),
    db.collection("projects").createIndex({ userId: 1, projectId: 1 }, unique),
    db.collection("passports").createIndex({ shareId: 1 }, unique),
    db.collection("payments").createIndex({ reference: 1 }, unique),
    db.collection("payments").createIndex({ userId: 1 }, { unique: true, partialFilterExpression: { status: "pending" } }),
    db.collection("quizAttempts").createIndex({ userId: 1, createdAt: -1 }),
    db.collection("assessments").createIndex({ userId: 1, stageId: 1 }),
  ]);
  return db;
}

const cache = globalThis as { mongo?: Promise<Db> };

export async function collections() {
  cache.mongo ??= connect().catch((e) => { cache.mongo = undefined; throw e; });
  const db = await cache.mongo;
  return {
    users: db.collection<User>("users"),
    progress: db.collection<Progress>("progress"),
    quizAttempts: db.collection<QuizAttempt>("quizAttempts"),
    bookmarks: db.collection<Lesson>("bookmarks"),
    assessments: db.collection<Attempt>("assessments"),
    projects: db.collection<Project>("projects"),
    passports: db.collection<Passport>("passports"),
    payments: db.collection<Payment>("payments"),
  };
}
