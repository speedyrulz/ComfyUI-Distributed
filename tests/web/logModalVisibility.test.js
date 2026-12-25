import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TIMEOUTS } from "../../web/constants.js";
import { createLogModal } from "../../web/ui/logModal.js";
import { installFakeDom } from "./fakeDom.js";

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

describe("log modal keyboard use", () => {
    let originalDocument;
    let docListeners;
    let created;

    beforeEach(() => {
        originalDocument = globalThis.document;
        docListeners = {};
        created = [];
        globalThis.document = {
            hidden: false,
            activeElement: null,
            createElement(tagName) {
                const element = fakeElement(tagName);
                element.focus = () => { globalThis.document.activeElement = element; };
                created.push(element);
                return element;
            },
            addEventListener(type, handler) { (docListeners[type] ||= new Set()).add(handler); },
            removeEventListener(type, handler) { docListeners[type]?.delete(handler); },
        };
        globalThis.requestAnimationFrame = () => 0;
    });

    afterEach(() => {
        globalThis.document = originalDocument;
    });

    const press = (key, shiftKey = false) => {
        const event = { key, shiftKey, preventDefault: vi.fn() };
        docListeners.keydown.forEach((handler) => handler(event));
        return event;
    };

    it("keeps Tab inside the dialog and lets you scroll the log with the keyboard", () => {
        const modal = createLogModal();
        modal.mount(fakeElement("div"), { workerName: "GPU 1", logData: { content: "" }, fetchLog: vi.fn() });
        const byClass = (name) => created.find((element) => element.className?.includes(name));
        const refresh = byClass("log-modal__refresh-input");
        const close = byClass("log-modal__close");
        const body = byClass("log-modal__body");

        expect(body.tabIndex).toBe(0);
        expect(document.activeElement).toBe(close);
        expect(press("Tab").preventDefault).not.toHaveBeenCalled();   // close -> log body, the browser's own move
        document.activeElement = body;
        const wrap = press("Tab");
        expect(wrap.preventDefault).toHaveBeenCalled();
        expect(document.activeElement).toBe(refresh);
        const back = press("Tab", true);
        expect(back.preventDefault).toHaveBeenCalled();
        expect(document.activeElement).toBe(body);
        document.activeElement = { tagName: "BODY" };                   // focus escaped to the page
        press("Tab");
        expect(document.activeElement).toBe(refresh);
        modal.unmount();
    });
});

describe("log modal text selection", () => {
    let dom;
    let originalRaf;
    let selection;

    beforeEach(() => {
        dom = installFakeDom();
        originalRaf = globalThis.requestAnimationFrame;
        globalThis.requestAnimationFrame = () => 0;
        selection = { isCollapsed: true, anchorNode: null, focusNode: null };
        vi.stubGlobal("getSelection", () => selection);
    });

    afterEach(() => {
        vi.unstubAllGlobals();
        globalThis.requestAnimationFrame = originalRaf;
        dom.restore();
    });

    function open(content) {
        const modal = createLogModal();
        modal.mount(document.body, { workerName: "GPU 1", logData: { content }, fetchLog: vi.fn() });
        const body = document.getElementById("distributed-log-content");
        // Stands for the text node a selection lives in: replacing the text removes it.
        const text = document.createElement("span");
        body.appendChild(text);
        return { modal, body, text };
    }

    it("leaves the text in place when a refresh brings nothing new", () => {
        const { modal, body, text } = open("Traceback");
        modal.update({ content: "Traceback" });
        expect(text.parentNode).toBe(body);
        modal.unmount();
    });

    it("waits with new lines while log text is selected, then shows them", () => {
        const { modal, body, text } = open("Traceback");
        selection = { isCollapsed: false, anchorNode: text, focusNode: text };
        modal.update({ content: "Traceback\nmore" });
        expect(text.parentNode).toBe(body);
        expect(body.textContent).toBe("Traceback");

        selection = { isCollapsed: true, anchorNode: text, focusNode: text };
        modal.update({ content: "Traceback\nmore" });
        expect(body.textContent).toBe("Traceback\nmore");
        modal.unmount();
    });
});
