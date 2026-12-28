type Translate = (key: string) => string;

const ROLE_KEYS: Record<string, string> = {
  user: "adminUsers.roleUser",
  researcher: "adminUsers.roleResearcher",
  administrator: "adminUsers.roleAdministrator",
};

const STATUS_KEYS: Record<string, string> = {
  active: "adminUsers.statusActive",
  inactive: "adminUsers.statusInactive",
  suspended: "adminUsers.statusSuspended",
};

/** Display name of a role; an unknown role is shown as stored. */
export function roleLabel(role: string, t: Translate): string {
  return ROLE_KEYS[role] ? t(ROLE_KEYS[role]) : role;
}

/** Display name of an account status; an unknown status is shown as stored. */
export function statusLabel(status: string, t: Translate): string {
  return STATUS_KEYS[status] ? t(STATUS_KEYS[status]) : status;
}
