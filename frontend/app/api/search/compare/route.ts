import { NextRequest, NextResponse } from "next/server";

export async function GET(request: NextRequest) {
  const { searchParams } = new URL(request.url);
  try {
    const baseUrl = process.env.BACKEND_URL || "http://127.0.0.1:8000";
    const backendUrl = `${baseUrl}/search/compare?${searchParams.toString()}`;
    const resp = await fetch(backendUrl, { cache: "no-store" });
    const data = await resp.json();
    return NextResponse.json(data, { status: resp.status });
  } catch (err: any) {
    return NextResponse.json(
      { error: "Failed to connect to FastAPI backend", detail: err.message },
      { status: 502 }
    );
  }
}
