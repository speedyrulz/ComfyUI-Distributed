import { describe, expect, it, vi } from 'vitest';
import { handleTunnelToggle } from '../../web/tunnelManager.js';

describe('public exposure', () => {
    it('needs both machine permission and informed confirmation, never for stop', async () => {
        const startTunnel = vi.fn().mockResolvedValue({ tunnel: { status: 'running' } });
        const stopTunnel = vi.fn().mockResolvedValue({ tunnel: { status: 'stopped' } });
        const extension = { api: { startTunnel, stopTunnel }, config: { worker_policy: { enforced: true } }, ui: { showToast: vi.fn() } };
        const confirm = vi.fn().mockReturnValue(false);
        vi.stubGlobal('confirm', confirm);
        try {
            await handleTunnelToggle(extension);
            expect(confirm).not.toHaveBeenCalled();
            extension.config.worker_policy.allow_tunnel = true;
            await handleTunnelToggle(extension);
            expect(confirm).toHaveBeenCalledWith(expect.stringMatching(/public/i));
            expect(startTunnel).not.toHaveBeenCalled();
            confirm.mockReturnValue(true);
            await handleTunnelToggle(extension);
            expect(startTunnel).toHaveBeenCalledTimes(1);
            extension.config.worker_policy.allow_tunnel = false;
            await handleTunnelToggle(extension);
            expect(stopTunnel).toHaveBeenCalledTimes(1);
        } finally { vi.unstubAllGlobals(); }
    });
    it('still asks for confirmation when approvals are off', async () => {
        const startTunnel = vi.fn().mockResolvedValue({ tunnel: { status: 'running' } });
        const extension = { api: { startTunnel }, config: { worker_policy: { enforced: false } }, ui: { showToast: vi.fn() } };
        const confirm = vi.fn().mockReturnValue(false);
        vi.stubGlobal('confirm', confirm);
        try {
            await handleTunnelToggle(extension);
            expect(confirm).toHaveBeenCalledTimes(1);
            expect(startTunnel).not.toHaveBeenCalled();
            confirm.mockReturnValue(true);
            await handleTunnelToggle(extension);
            expect(startTunnel).toHaveBeenCalledTimes(1);
        } finally { vi.unstubAllGlobals(); }
    });
});
