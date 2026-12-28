import { fireEvent, render, screen } from "@testing-library/react";
import { AppSidebar } from "@/components/AppSidebar";

const mockPush = jest.fn();
const mockSetOpenMobile = jest.fn();
const mockSetActiveId = jest.fn();
let mockPathname = "/";
let mockUser = { displayName: "", username: "" };

jest.mock("next/navigation", () => ({
  usePathname: () => mockPathname,
  useRouter: () => ({ push: mockPush }),
}));
jest.mock("@/components/ui/sidebar", () => {
  const actual = jest.requireActual("@/components/ui/sidebar");
  const pass = ({ children }: { children?: React.ReactNode }) => <div>{children}</div>;
  return {
    ...actual,
    Sidebar: pass,
    SidebarRail: () => null,
    SidebarMenuButton: ({ children, onClick }: { children?: React.ReactNode; onClick?: () => void }) => (
      <button onClick={onClick}>{children}</button>
    ),
    SidebarMenuAction: ({ children }: { children?: React.ReactNode }) => <button>{children}</button>,
    useSidebar: () => ({ setOpenMobile: mockSetOpenMobile }),
  };
});
jest.mock("@/hooks/useI18n", () => ({
  useI18n: () => jest.requireActual("@/lib/testing/i18n").testI18n.en,
}));
jest.mock("@/hooks/useProfile", () => ({ useProfile: () => ({ appName: "Steuermann" }) }));
jest.mock("@/context/RoleContext", () => ({ useRole: () => ({ isAdmin: true, canAccessRag: true }) }));
jest.mock("@/context/SessionContext", () => ({ useCurrentUser: () => mockUser }));
jest.mock("@/components/LayoutShell", () => ({
  useConversationContext: () => ({
    conversations: [{ id: "c1", title: "First chat", pinned: false }],
    activeId: null,
    setActiveId: mockSetActiveId,
    update: jest.fn(),
    remove: jest.fn(),
    rename: jest.fn(),
  }),
}));

beforeEach(() => {
  jest.clearAllMocks();
  mockPathname = "/";
  mockUser = { displayName: "Alice Smith", username: "alice" };
});

test("shows the signed-in user, not a fixed name", () => {
  render(<AppSidebar />);
  expect(screen.getByText("Alice Smith")).toBeInTheDocument();
  expect(screen.getByText("AS")).toBeInTheDocument();
});

test("choosing a chat closes the mobile sidebar", () => {
  render(<AppSidebar />);
  fireEvent.click(screen.getByText("First chat"));
  expect(mockSetActiveId).toHaveBeenCalledWith("c1");
  expect(mockSetOpenMobile).toHaveBeenCalledWith(false);
  expect(mockPush).not.toHaveBeenCalled();
});

test("choosing a page closes the mobile sidebar and opens the page", () => {
  render(<AppSidebar />);
  fireEvent.click(screen.getByText("Metrics"));
  expect(mockSetOpenMobile).toHaveBeenCalledWith(false);
  expect(mockPush).toHaveBeenCalledWith("/metrics");
});
