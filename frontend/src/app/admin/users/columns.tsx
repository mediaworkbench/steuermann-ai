"use client"

import type { ColumnDef } from "@tanstack/react-table"
import type { DataTableFeatures } from "@/components/ui/data-table"
import { KeyRound, Loader2, Trash2 } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import type { AdminUser } from "@/lib/api"
import { roleLabel, statusLabel } from "@/lib/userLabels"

export function createColumns(
  deps: {
    selfId: string
    roles: string[]
    statuses: readonly string[]
    busyId: string | null
    onUpdate: (user: AdminUser, body: { role?: string; status?: string; reset_password?: boolean }, successMsg: string) => void
    onDelete: (user: AdminUser) => void
    t: (key: string, vars?: Record<string, string | number>) => string
  }
): ColumnDef<DataTableFeatures, AdminUser>[] {
  const { selfId, roles, statuses, busyId, onUpdate, onDelete, t } = deps

  return [
    {
      accessorKey: "username",
      header: t("adminUsers.username"),
      cell: ({ row }) => {
        const u = row.original
        const isSelf = u.user_id === selfId
        return (
          <span className="font-medium">
            {u.username}
            {isSelf && <span className="ml-2 text-xs text-muted-foreground">{t("adminUsers.you")}</span>}
          </span>
        )
      },
    },
    {
      accessorKey: "email",
      header: t("adminUsers.email"),
      cell: ({ row }) => (
        <span className="text-muted-foreground">{row.original.email}</span>
      ),
    },
    {
      accessorKey: "role_name",
      header: t("adminUsers.role"),
      cell: ({ row }) => {
        const u = row.original
        const isSelf = u.user_id === selfId
        const rowBusy = busyId === u.user_id
        return (
          <Select
            value={u.role_name ?? "user"}
            disabled={rowBusy || isSelf}
            onValueChange={(v) => onUpdate(u, { role: v }, t("adminUsers.roleUpdated"))}
          >
            <SelectTrigger aria-label={t("adminUsers.roleFor", { name: u.username })} className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {roles.map((r) => (
                <SelectItem key={r} value={r}>{roleLabel(r, t)}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        )
      },
    },
    {
      accessorKey: "status",
      header: t("adminUsers.status"),
      cell: ({ row }) => {
        const u = row.original
        const isSelf = u.user_id === selfId
        const rowBusy = busyId === u.user_id
        return (
          <Select
            value={u.status}
            disabled={rowBusy || isSelf}
            onValueChange={(v) => onUpdate(u, { status: v }, t("adminUsers.statusUpdated"))}
          >
            <SelectTrigger aria-label={t("adminUsers.statusFor", { name: u.username })} className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {statuses.map((s) => (
                <SelectItem key={s} value={s}>{statusLabel(s, t)}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        )
      },
    },
    {
      id: "flags",
      header: t("adminUsers.flags"),
      cell: ({ row }) => {
        const u = row.original
        return u.must_change_password ? (
          <Badge variant="outline">{t("adminUsers.mustChangePassword")}</Badge>
        ) : null
      },
    },
    {
      id: "actions",
      header: () => <div className="text-right">{t("adminUsers.actions")}</div>,
      cell: ({ row }) => {
        const u = row.original
        const isSelf = u.user_id === selfId
        const rowBusy = busyId === u.user_id
        return (
          <div className="flex items-center justify-end gap-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={rowBusy}
              onClick={() => onUpdate(u, { reset_password: true }, t("adminUsers.passwordReset"))}
            >
              {rowBusy ? <Loader2 className="size-4 animate-spin" /> : <KeyRound className="size-4" />}
              <span>{t("adminUsers.resetPassword")}</span>
            </Button>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label={t("adminUsers.deleteUser", { name: u.username })}
              disabled={rowBusy || isSelf}
              onClick={() => onDelete(u)}
            >
              <Trash2 className="size-4 text-destructive" />
            </Button>
          </div>
        )
      },
    },
  ]
}
