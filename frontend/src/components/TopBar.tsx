import { PanelLeft, Plus } from 'lucide-react';
import type { ProviderSpec } from '../types/docmind';
import { ProviderMenu } from './ProviderMenu';

interface TopBarProps {
  providers: ProviderSpec[];
  providerId: string;
  modelId: string;
  customModel: string;
  isReady: (providerId: string) => boolean;
  onSelectProvider: (providerId: string, modelId: string) => void;
  onOpenKeys: (providerId?: string) => void;
  onToggleSidebar: () => void;
  onNewChat: () => void;
  activeCount: number;
}

export function TopBar({
  providers,
  providerId,
  modelId,
  customModel,
  isReady,
  onSelectProvider,
  onOpenKeys,
  onToggleSidebar,
  onNewChat,
  activeCount,
}: TopBarProps) {
  return (
    <header className="h-[48px] px-4 bg-[#08090a] border-b border-[rgba(255,255,255,0.07)] flex items-center justify-between shrink-0 z-30">
      <div className="flex items-center gap-2 min-w-0">
        <button
          type="button"
          onClick={onToggleSidebar}
          className="h-[28px] px-1.5 rounded-[6px] text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d] flex items-center gap-1.5 transition-crisp"
          aria-label="Toggle sources panel"
          title="Toggle sources (Ctrl+B)"
        >
          <PanelLeft className="w-4 h-4" />
          <span className="text-[12px] font-medium md:hidden whitespace-nowrap">
            Sources{activeCount > 0 ? ` (${activeCount})` : ''}
          </span>
        </button>

        <div className="flex items-center gap-2 select-none">
          <svg
            width="18"
            height="18"
            viewBox="0 0 20 20"
            fill="none"
            aria-hidden="true"
            className="shrink-0"
          >
            <rect
              x="2.5"
              y="2.5"
              width="15"
              height="15"
              rx="4"
              stroke="#5e6ad2"
              strokeWidth="1.5"
            />
            <path
              d="M6.5 7H13.5M6.5 10H11.5M6.5 13H9.5"
              stroke="#f7f8f8"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
          </svg>
          <span className="hidden sm:inline text-[13.5px] font-semibold tracking-[-0.02em] text-[#f7f8f8] whitespace-nowrap">
            DocMind
          </span>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <ProviderMenu
          providers={providers}
          providerId={providerId}
          modelId={modelId}
          customModel={customModel}
          isReady={isReady}
          onSelect={onSelectProvider}
          onOpenKeys={onOpenKeys}
        />

        <button
          type="button"
          onClick={onNewChat}
          className="h-[30px] px-2.5 rounded-[6px] border border-[rgba(255,255,255,0.07)] text-[12.5px] font-medium text-[#f7f8f8] hover:bg-[#1b1c1d] flex items-center gap-1.5 transition-crisp whitespace-nowrap"
          title="Start a new chat"
        >
          <Plus className="w-3.5 h-3.5 text-[#8a8f98] sm:hidden" />
          <span className="hidden sm:inline">New Chat</span>
        </button>
      </div>
    </header>
  );
}
