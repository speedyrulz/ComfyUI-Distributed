import { afterEach, describe, expect, it, vi } from 'vitest';
// The mocked ComfyUI api object is created here so the test can reach it without
// importing a module that exists only as a mock.
const { api } = vi.hoisted(() => ({ api: { clientId: 'test-client' } }));
vi.mock('../../scripts/api.js', () => ({ api }));
vi.mock('../../web/workerLifecycle.js', () => ({
    checkAllWorkerStatuses: vi.fn(),
}));
vi.mock('../../web/workerUtils.js', () => ({
    applyProbeResultToWorkerDot: vi.fn(),
    findNodesByClass: (prompt, cls) => Object.values(prompt).filter(node => node.class_type === cls),
}));
import { setupInterceptor } from '../../web/executionUtils.js';

const prompt = { output: { '1': { class_type: 'DistributedImageListStart', inputs: {} } } };
function extension(workers, online = true) {
    return {
        isEnabled: true, enabledWorkers: workers, log: vi.fn(), config: { settings: {} },
        originalQueuePrompt: vi.fn().mockResolvedValue({ prompt_id: 'local' }),
        api: { getWorkerStatus: vi.fn().mockResolvedValue({ workers: { one: { state: online ? 'online' : 'offline' } } }),
            getServerlessStatus: vi.fn(),
            queueDistributed: vi.fn().mockResolvedValue({ prompt_id: 'distributed' }) },
        ui: { showToast: vi.fn() },
    };
}
afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
});
describe('image-list queue interception', () => {
    it('routes image-list graphs through backend orchestration', async () => {
        vi.useFakeTimers();
        const ext = extension([{ id: 'one', type: 'local' }]);
        setupInterceptor(ext);
        expect(await api.queuePrompt(0, prompt)).toEqual({ prompt_id: 'distributed' });
        expect(ext.api.queueDistributed).toHaveBeenCalledWith(expect.objectContaining({ enabled_worker_ids: ['one'] }));
        expect(ext.originalQueuePrompt).not.toHaveBeenCalled();
    });
    it('does not fall back when orchestrator-only workers are offline', async () => {
        vi.useFakeTimers();
        const ext = extension([{ id: 'one', type: 'local' }], false);
        ext.config.settings.master_delegate_only = true;
        setupInterceptor(ext);
        await expect(api.queuePrompt(0, prompt)).rejects.toThrow('requires an active direct worker');
        expect(ext.originalQueuePrompt).not.toHaveBeenCalled();
        expect(ext.api.queueDistributed).not.toHaveBeenCalled();
    });
    it('does not probe serverless providers for an image-list job', async () => {
        vi.useFakeTimers();
        const ext = extension([{ id: 'pool', type: 'serverless' }]);
        setupInterceptor(ext);
        expect(await api.queuePrompt(0, prompt)).toEqual({ prompt_id: 'distributed' });
        expect(ext.api.queueDistributed).toHaveBeenCalledWith(expect.objectContaining({ enabled_worker_ids: [], delegate_master: false }));
        expect(ext.api.getServerlessStatus).not.toHaveBeenCalled();
        expect(ext.originalQueuePrompt).not.toHaveBeenCalled();
    });
    it.each([{ workers: [] }, { workers: [{ id: 'one', type: 'local' }] }])('queues master-only through orchestration when no workers are online: $workers', async ({ workers }) => {
        vi.useFakeTimers();
        const ext = extension(workers, false);
        setupInterceptor(ext);
        expect(await api.queuePrompt(0, prompt)).toEqual({ prompt_id: 'distributed' });
        expect(ext.api.queueDistributed).toHaveBeenCalledWith(expect.objectContaining({ enabled_worker_ids: [], delegate_master: false }));
        expect(ext.originalQueuePrompt).not.toHaveBeenCalled();
    });
    it('passes orchestrator-only mode to backend when workers are online', async () => {
        vi.useFakeTimers();
        const ext = extension([{ id: 'one', type: 'local' }]);
        ext.config.settings.master_delegate_only = true;
        setupInterceptor(ext);
        await api.queuePrompt(0, prompt);
        expect(ext.api.queueDistributed).toHaveBeenCalledWith(expect.objectContaining({ delegate_master: true }));
    });
    it('does not bypass backend errors with local execution', async () => {
        vi.useFakeTimers();
        const ext = extension([]);
        ext.api.queueDistributed.mockRejectedValue(new Error('invalid region'));
        setupInterceptor(ext);
        await expect(api.queuePrompt(0, prompt)).rejects.toThrow('Distributed run failed: invalid region');
        expect(ext.api.queueDistributed).toHaveBeenCalled();
        expect(ext.originalQueuePrompt).not.toHaveBeenCalled();
    });
    it('stops the run with an error when the cloudflare master is unreachable', async () => {
        vi.stubGlobal('window', { location: { protocol: 'https:' } });
        vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')));
        const ext = extension([{ id: 'one', type: 'local' }]);
        ext.config.master = { host: 'abc.trycloudflare.com' };
        ext.ui.showCloudflareWarning = vi.fn();
        setupInterceptor(ext);
        await expect(api.queuePrompt(0, prompt)).rejects.toThrow('abc.trycloudflare.com is not reachable');
        expect(ext.ui.showCloudflareWarning).toHaveBeenCalledWith(ext, 'abc.trycloudflare.com');
        expect(ext.api.queueDistributed).not.toHaveBeenCalled();
    });
    it('checks the cloudflare master over https when the UI is on http', async () => {
        vi.useFakeTimers();
        vi.stubGlobal('window', { location: { protocol: 'http:' } });
        const fetch = vi.fn().mockResolvedValue({ ok: true });
        vi.stubGlobal('fetch', fetch);
        const ext = extension([{ id: 'one', type: 'local' }]);
        ext.config.master = { host: 'abc.trycloudflare.com' };
        setupInterceptor(ext);
        expect(await api.queuePrompt(0, prompt)).toEqual({ prompt_id: 'distributed' });
        expect(fetch).toHaveBeenCalledWith('https://abc.trycloudflare.com/prompt', expect.anything());
    });
    it('does not replace an unavailable paid pool with a local run', async () => {
        vi.useFakeTimers();
        const ext = extension([{ id: 'pool', type: 'serverless', media_profile: 'comfy-media-v1' }]);
        ext.api.getServerlessStatus.mockResolvedValue({ ok: false });
        ext.config.worker_policy = { enforced: true };
        ext.config.workers = ext.enabledWorkers.map(worker => ({ ...worker, enabled: true }));
        ext.config.worker_policy.workers = [{ id: 'pool', approved: true, target: 'ep' }];
        ext.api.getConfig = vi.fn().mockResolvedValue(ext.config);
        setupInterceptor(ext);
        for (const class_type of ['DistributedCollector', 'DistributedImageListStart']) {
            await expect(api.queuePrompt(0, { output: { '1': { class_type, inputs: {} } } })).rejects.toThrow('paid pool is unavailable');
        }
        expect(ext.originalQueuePrompt).not.toHaveBeenCalled();
        expect(ext.api.queueDistributed).not.toHaveBeenCalled();
        expect(ext.api.getServerlessStatus).toHaveBeenCalledTimes(2);
    });
    it('uses a typed-media pool for an image list', async () => {
        vi.useFakeTimers();
        const ext = extension([{ id: 'pool', type: 'serverless', media_profile: 'comfy-media-v1' }]);
        ext.api.getServerlessStatus.mockResolvedValue({ ok: true });
        setupInterceptor(ext);
        await api.queuePrompt(0, prompt);
        expect(ext.api.queueDistributed).toHaveBeenCalledWith(expect.objectContaining({ enabled_worker_ids: ['pool'] }));
    });
    it('stops when approvals are on and no enabled worker has one', async () => {
        vi.useFakeTimers();
        const ext = extension([]);
        ext.config = { settings: {}, workers: [{ id: 'one', enabled: true }], worker_policy: { enforced: true, workers: [] } };
        setupInterceptor(ext);
        await expect(api.queuePrompt(0, prompt)).rejects.toThrow('No enabled worker has approval');
        expect(ext.api.queueDistributed).not.toHaveBeenCalled();
    });
    it('preserves ordinary prompt handling', async () => {
        const ext = extension([]);
        setupInterceptor(ext);
        expect(await api.queuePrompt(0, { output: {} })).toEqual({ prompt_id: 'local' });
        expect(ext.api.queueDistributed).not.toHaveBeenCalled();
    });
});
