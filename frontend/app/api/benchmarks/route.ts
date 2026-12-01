import { NextResponse } from "next/server";

export async function GET() {
  const baseUrl = process.env.BACKEND_URL || "http://127.0.0.1:8000";
  try {
    const resp = await fetch(`${baseUrl}/benchmarks`, { cache: "no-store" });
    const data = await resp.json();
    return NextResponse.json(data, { status: resp.status });
  } catch (err: any) {
    return NextResponse.json(
      { error: "Failed to connect to FastAPI backend", detail: err.message },
      { status: 502 }
    );
  }
}
