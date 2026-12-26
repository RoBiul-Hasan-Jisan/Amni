import { getApps, initializeApp } from "firebase/app";
import { createUserWithEmailAndPassword, getAuth, sendPasswordResetEmail, signInWithEmailAndPassword, updateProfile, type User } from "firebase/auth";
import { signIn } from "next-auth/react";

const auth = () => getAuth(getApps()[0] ?? initializeApp({
  apiKey: process.env.NEXT_PUBLIC_FIREBASE_API_KEY,
  authDomain: process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN,
  projectId: process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID,
  appId: process.env.NEXT_PUBLIC_FIREBASE_APP_ID,
}));

async function startSession(user: User) {
  const res = await signIn("credentials", { idToken: await user.getIdToken(true), redirect: false });
  return { error: res?.error ? "Sign-in failed. Try again." : null };
}

export async function emailSignIn(email: string, password: string) {
  try {
    return await startSession((await signInWithEmailAndPassword(auth(), email, password)).user);
  } catch {
    return { error: "That email and password don't match an account." };
  }
}

export async function emailSignUp(name: string, email: string, password: string) {
  try {
    const { user } = await createUserWithEmailAndPassword(auth(), email, password);
    await updateProfile(user, { displayName: name });
    return await startSession(user);
  } catch (e) {
    const used = (e as { code?: string }).code === "auth/email-already-in-use";
    return { error: used ? "An account with that email already exists." : "The account could not be created. Check your details and try again." };
  }
}

export async function resetPassword(email: string) {
  if (!email) return "Enter your email first.";
  try {
    await sendPasswordResetEmail(auth(), email);
  } catch {
    return "The reset email could not be sent. Check the address.";
  }
  return "If that email has an account, a reset link is on its way.";
}
