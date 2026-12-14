import "./globals.css";
import React from "react";
import { JetBrains_Mono, Newsreader, Plus_Jakarta_Sans } from "next/font/google";

const fontSans = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-sans",
  display: "swap",
});

const fontSerif = Newsreader({
  subsets: ["latin"],
  variable: "--font-serif",
  display: "swap",
});

const fontMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata = {
  title: "Financial Knowledge Graph & Temporal Retrieval",
  description: "Entity-Resolved Temporal Knowledge Graph, Grounded Retrieval & Market Impact Analytics",
  icons: {
    icon: "/ha.png",
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      className={`${fontSans.variable} ${fontSerif.variable} ${fontMono.variable}`}
    >
      <body className="bg-canvas text-ink font-sans min-h-screen antialiased flex flex-col">
        {children}
      </body>
    </html>
  );
}
