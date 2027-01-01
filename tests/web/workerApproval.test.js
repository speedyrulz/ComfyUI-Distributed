import { describe, expect, it } from 'vitest';
import { approval, approvedWorkers, checkSelection, initialStatus, labelFor, renderWorkerRecipient } from '../../web/workerApproval.js';

const worker = { id: 'gpu', type: 'local', enabled: true, port: 8191 };
const entry = { id: 'gpu', state: 'ready', approved: true, target: 'http://127.0.0.1:8191' };
const config = { workers: [worker], worker_policy: { enforced: true, workers: [entry] } };

describe('owner approval', () => {
    it('filters drafts and reports permission separately from enabled state', () => {
        expect(approvedWorkers({ workers: [worker], worker_policy: { enforced: true } })).toEqual([]);
        expect(approvedWorkers(config)).toEqual([worker]);
        expect(labelFor(config, { ...worker, enabled: false })).toBe('Off');
        expect(labelFor(config, { id: 'other' })).toBe('Needs approval');
        expect(initialStatus(config, { id: 'other', enabled: true })).toBe('Not approved');
    });
    it('stale tabs cannot send selected work after revocation, disable or replacement', () => {
        for (const current of [
            { ...config, worker_policy: { enforced: true, workers: [] } },
            { ...config, workers: [{ ...worker, enabled: false }] },
            { ...config, worker_policy: { enforced: true, workers: [{ ...entry, target: 'http://127.0.0.1:8192' }] } },
        ]) expect(() => checkSelection(config, current, [worker])).toThrow(/refresh/i);
        expect(() => checkSelection(config, config, [worker])).not.toThrow();
    });
    it('asks for nothing while approvals are off', () => {
        for (const worker_policy of [undefined, { enforced: false, workers: [{ id: 'gpu', state: 'needs_approval', approved: false }] }]) {
            const off = { workers: [worker], worker_policy };
            expect(approvedWorkers(off)).toEqual([worker]);
            expect(approval(off, worker)).toMatchObject({ approved: true, can_launch: true });
            expect(renderWorkerRecipient(off, worker)).toBeNull();
            expect(initialStatus(off, worker)).toBe('Checking…');
        }
    });
});
