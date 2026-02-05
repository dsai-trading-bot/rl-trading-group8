"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";
import { BarChart3, TrendingUp, Home } from "lucide-react";

const navigation = [
  {
    name: "Home",
    href: "/",
    icon: Home,
  },
  {
    name: "Live Performance",
    href: "/live-performance",
    icon: TrendingUp,
  },
  {
    name: "Statistical Results",
    href: "/statistical-results",
    icon: BarChart3,
  },
  // {
  //   name: "Settings",
  //   href: "/settings",
  //   icon: Settings,
  // },
];

interface SidebarProps {
  className?: string;
  onNavigate?: () => void;
  showHeader?: boolean;
}

export function Sidebar({ className, onNavigate, showHeader = true }: SidebarProps) {
  const pathname = usePathname();

  return (
    <aside className={cn("w-64 border-r bg-card h-full p-4", className)}>
      {showHeader && (
        <div className="mb-8 px-2">
          <h1 className="font-bold text-lg">Trading Bot</h1>
          <p className="text-xs text-muted-foreground">Data Science & Artificial Intelligence</p>
        </div>
      )}

      <nav className="space-y-1">
        {navigation.map((item) => {
          const isActive = pathname === item.href;
          return (
            <Link
              key={item.name}
              href={item.href}
              onClick={onNavigate}
              className={cn(
                "flex items-center gap-3 px-3 py-2 rounded-md text-sm font-medium transition-colors",
                isActive
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground hover:bg-accent hover:text-accent-foreground"
              )}
            >
              <item.icon className="h-4 w-4" />
              {item.name}
            </Link>
          );
        })}
      </nav>
    </aside>
  );
}
