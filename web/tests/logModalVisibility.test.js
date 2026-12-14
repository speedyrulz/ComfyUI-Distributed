import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TIMEOUTS } from "../constants.js";
import { createLogModal } from "../ui/logModal.js";

function fakeElement(tagName) {
    const listeners = {};
    return {
        tagName, style: {}, children: [], attributes: {},
        classList: { add() {}, remove() {} },
        appendChild(child) { this.children.push(child); },
        setAttribute(name, value) { this.attributes[name] = value; },
        addEventListener(type, handler) { (listeners[type] ||= []).push(handler); },
        remove() {}, focus() {},
    };
}

describe("log modal polling", () => {
    let originalDocument;
    let originalRaf;
    let docListeners;

    beforeEach(() => {
        vi.useFakeTimers();
        originalDocument = globalThis.document;
        originalRaf = globalThis.requestAnimationFrame;
        docListeners = {};
        globalThis.document = {
            hidden: false,
            activeElement: null,
            createElement: fakeElement,
            addEventListener(type, handler) { (docListeners[type] ||= new Set()).add(handler); },
            removeEventListener(type, handler) { docListeners[type]?.delete(handler); },
        };
        globalThis.requestAnimationFrame = () => 0;
    });

    afterEach(() => {
        globalThis.document = originalDocument;
        globalThis.requestAnimationFrame = originalRaf;
        vi.useRealTimers();
    });

    it("skips fetches while the tab is hidden and fetches once when it returns", async () => {
        const fetchLog = vi.fn().mockResolvedValue({ content: "line" });
        const modal = createLogModal();
        modal.mount(fakeElement("div"), { workerName: "GPU 1", logData: { content: "" }, fetchLog });

        await vi.advanceTimersByTimeAsync(TIMEOUTS.LOG_REFRESH);
        expect(fetchLog).toHaveBeenCalledTimes(1);

        document.hidden = true;
        await vi.advanceTimersByTimeAsync(TIMEOUTS.LOG_REFRESH * 3);
        expect(fetchLog).toHaveBeenCalledTimes(1);

        document.hidden = false;
        docListeners.visibilitychange.forEach((handler) => handler());
        await vi.advanceTimersByTimeAsync(0);
        expect(fetchLog).toHaveBeenCalledTimes(2);

        modal.unmount();
        expect(docListeners.visibilitychange.size).toBe(0);
        await vi.advanceTimersByTimeAsync(TIMEOUTS.LOG_REFRESH * 2);
        expect(fetchLog).toHaveBeenCalledTimes(2);
    });
});
