// Creates (or with --remove, deletes) a demo learner with Pro access.
import { randomBytes, randomUUID } from "node:crypto";
import { cert, initializeApp } from "firebase-admin/app";
import { getAuth } from "firebase-admin/auth";
import { MongoClient } from "mongodb";

const email = "demo@example.com";
const env = process.env;
const auth = getAuth(initializeApp({
  credential: cert({
    projectId: env.FIREBASE_PROJECT_ID,
    clientEmail: env.FIREBASE_CLIENT_EMAIL,
    privateKey: env.FIREBASE_PRIVATE_KEY?.replace(/\\n/g, "\n"),
  }),
}));
const client = await new MongoClient(env.DATABASE_URL).connect();
const db = client.db();

try {
  const existing = await auth.getUserByEmail(email).catch((e) => {
    if (e.code === "auth/user-not-found") return null;
    throw e;
  });

  if (process.argv.includes("--remove")) {
    const user = await db.collection("users").findOne({ email });
    if (user) {
      for (const name of ["progress", "quizAttempts", "bookmarks", "assessments", "projects", "payments"])
        await db.collection(name).deleteMany({ userId: user._id });
      await db.collection("passports").deleteOne({ _id: user._id });
      await db.collection("users").deleteOne({ _id: user._id });
    }
    if (existing) await auth.deleteUser(existing.uid);
    console.log("Demo account removed.");
  } else {
    // A new password on every run, so none is stored in the code.
    const password = randomBytes(9).toString("base64url");
    const details = { password, displayName: "Demo Learner", emailVerified: true };
    const fb = existing ? await auth.updateUser(existing.uid, details) : await auth.createUser({ email, ...details });

    const user = await db.collection("users").findOneAndUpdate(
      { email },
      { $set: { firebaseUid: fb.uid, name: "Demo Learner" }, $setOnInsert: { _id: randomUUID(), image: null } },
      { upsert: true, returnDocument: "after" },
    );
    await db.collection("payments").updateOne(
      { reference: "DEMO-PRO" },
      {
        $set: { userId: user._id, status: "paid", amountBdt: 0, paidUntil: new Date(Date.now() + 30 * 86_400_000) },
        $setOnInsert: { _id: randomUUID(), createdAt: new Date(), events: [] },
      },
      { upsert: true },
    );
    console.log(`Email:    ${email}\nPassword: ${password}\nUser ID:  ${user._id}`);
  }
} finally {
  await client.close();
}
