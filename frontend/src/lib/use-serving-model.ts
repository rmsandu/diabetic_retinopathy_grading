import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { fetchAuthConfig } from "@/lib/api-client";

/**
 * Version of the model the server runs ("run@weights-hash"), or null until known. Only read after
 * the first client render, so a server-rendered page and its hydration always agree.
 */
export function useServingModelVersion(): string | null {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  const { data } = useQuery({
    queryKey: ["config"],
    queryFn: fetchAuthConfig,
    staleTime: Infinity,
    enabled: mounted,
  });
  return mounted ? (data?.modelVersion ?? null) : null;
}
