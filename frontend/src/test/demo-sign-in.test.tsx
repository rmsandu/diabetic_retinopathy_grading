/** Sign-in page of the public demo (config.demo): one guest button, no password form. */
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ComponentType } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

const navigate = vi.fn();
vi.mock("@tanstack/react-router", () => ({
  createFileRoute: () => (options: { component: ComponentType }) => ({ options }),
  useNavigate: () => navigate,
}));

const { Route } = await import("@/routes/auth");
const AuthPage = (Route as unknown as { options: { component: ComponentType } }).options.component;

function mockBackend(config: Record<string, unknown>) {
  const fetchMock = vi.fn(async (url: string) => {
    if (url.endsWith("/config")) return Response.json(config);
    if (url.endsWith("/auth/demo"))
      return Response.json({
        token: "guest-token",
        user: { id: "g1", email: "guest-1@guest.demo", role: "clinician" },
      });
    return Response.json({ detail: "unexpected" }, { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
  navigate.mockReset();
  localStorage.clear();
});

describe("Sign-in page", () => {
  it("offers the guest demo and no password form in the public demo", async () => {
    const fetchMock = mockBackend({ googleClientId: null, passwordSignup: false, demo: true });
    render(<AuthPage />);

    const guest = await screen.findByRole("button", { name: /try the demo as a guest/i });
    expect(screen.queryByLabelText("Password")).not.toBeInTheDocument();

    fireEvent.click(guest);
    await waitFor(() => expect(navigate).toHaveBeenCalledWith({ to: "/workbench", replace: true }));
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringMatching(/\/auth\/demo$/),
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("shows the password form and no guest button on a workbench server", async () => {
    mockBackend({ googleClientId: null, passwordSignup: true });
    render(<AuthPage />);

    expect(await screen.findByLabelText("Password")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /guest/i })).not.toBeInTheDocument();
  });
});
