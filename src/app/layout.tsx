import React from "react";
import type { Metadata, Viewport } from "next";

import { Nunito } from "next/font/google";

import { Analytics } from "@vercel/analytics/next";


import { AuthProvider } from "@/frontend/components/layout/auth-provider";

import "./globals.css";

const nunito = Nunito({ subsets: ["latin"], variable: "--font-nunito", display: "swap" });

// ========================================
// BASE URL
// ========================================
const BASE_URL = process.env.NEXT_PUBLIC_SITE_URL || "https://amni.dev";

// ========================================
// METADATA
// ========================================
export const metadata: Metadata = {
  metadataBase: new URL(BASE_URL),

  title: {
    default: "Amni — Learn computer science like an engineer",
    template: "%s | Amni",
  },

  description:
    "A structured, visual path through data structures, algorithms, operating systems, and machine learning — with working code in four languages and interview prep built in.",

  keywords: [
    "computer science",
    "data structures",
    "algorithms",
    "dsa",
    "operating systems",
    "dbms",
    "computer networks",
    "system design",
    "machine learning",
    "interview preparation",
    "software engineering",
    "coding interviews",
    "visual learning",
  ],

  authors: [{ name: "Amni", url: BASE_URL }],
  creator: "Amni",
  publisher: "Amni",

  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
      "max-video-preview": -1,
      "max-image-preview": "large",
      "max-snippet": -1,
    },
  },

  openGraph: {
    title: "Amni — Learn computer science like an engineer",
    description:
      "A structured, visual path through data structures, algorithms, systems, and machine learning.",
    url: BASE_URL,
    siteName: "Amni",
    locale: "en_US",
    type: "website",
    images: [{ url: "/logo.png", width: 1200, height: 630, alt: "Amni" }],
  },

  twitter: {
    card: "summary_large_image",
    title: "Amni — Learn computer science like an engineer",
    description: "Learn DSA, OS, DBMS, Networks, and ML — interactively.",
    images: ["/logo.png"],
  },

  icons: { icon: "/brand/logo.webp" },
};

// ========================================
// VIEWPORT
// ========================================
export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#ffffff",
};

// ========================================
// ROOT LAYOUT
// ========================================
export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body
        suppressHydrationWarning
        className={`${nunito.variable} min-h-screen overflow-x-clip bg-background font-sans antialiased`}
      >
        <AuthProvider>
          {children}
        </AuthProvider>

        <Analytics />
      </body>
    </html>
  );
}

