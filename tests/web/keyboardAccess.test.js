import { describe, expect, it, vi } from "vitest";

import { makeKeyboardActivatable } from "../../web/ui/buttonHelpers.js";

function fakeElement() {
    const listeners = {};
    return {
        attributes: {},
        setAttribute(name, value) { this.attributes[name] = value; },
        addEventListener(type, handler) { (listeners[type] ||= []).push(handler); },
        press(key, target = this) {
            const event = { key, target, preventDefault: vi.fn() };
            listeners.keydown.forEach((handler) => handler(event));
            return event;
        },
        pressEvent(event) { listeners.keydown.forEach((handler) => handler(event)); },
        click: vi.fn(),
    };
}

describe("makeKeyboardActivatable", () => {
    it("makes a clickable element focusable and announced as a button", () => {
        const element = makeKeyboardActivatable(fakeElement(), "Add new worker");
        expect(element.tabIndex).toBe(0);
        expect(element.attributes.role).toBe("button");
        expect(element.attributes["aria-label"]).toBe("Add new worker");
    });

    it("activates on Enter and Space and stops Space from scrolling", () => {
        const element = makeKeyboardActivatable(fakeElement());
        const space = element.press(" ");
        element.press("Enter");
        expect(element.click).toHaveBeenCalledTimes(2);
        expect(space.preventDefault).toHaveBeenCalled();
    });

    it("ignores a held key, so holding Enter on Add worker adds one worker", () => {
        const element = makeKeyboardActivatable(fakeElement());
        element.press("Enter");
        const repeat = { key: "Enter", target: element, repeat: true, preventDefault: vi.fn() };
        element.pressEvent(repeat);
        expect(element.click).toHaveBeenCalledTimes(1);
        expect(repeat.preventDefault).toHaveBeenCalled();
    });

    it("leaves other keys and keys on inner controls alone", () => {
        const element = makeKeyboardActivatable(fakeElement());
        element.press("a");
        element.press("Enter", { tagName: "BUTTON" });
        expect(element.click).not.toHaveBeenCalled();
    });
});

describe("worker enable checkbox", () => {
    it("uses the state Space gave the checkbox instead of flipping it back", async () => {
        const originalDocument = globalThis.document;
        globalThis.document = {
            createElement: (tagName) => ({
                tagName, style: {}, classList: { add() {} },
                children: [], appendChild(child) { this.children.push(child); },
                setAttribute(name, value) { this[name] = value; },
            }),
        };
        try {
            const { DistributedUI } = await import("../../web/ui.js");
            const ui = new DistributedUI();
            const extension = { updateWorkerEnabled: vi.fn() };
            const column = ui.createCheckboxOrIconColumn(
                { enabled: true }, { id: "w1", name: "GPU 1", enabled: false }, extension,
            );
            const checkbox = column.children[0];
            expect(checkbox["aria-label"]).toBe("Use GPU 1");

            // Space on the focused checkbox: the browser ticks it, then the click bubbles.
            checkbox.checked = true;
            await column.onclick({ target: checkbox });
            expect(extension.updateWorkerEnabled).toHaveBeenLastCalledWith("w1", true);

            // A click elsewhere on the column flips it.
            await column.onclick({ target: column });
            expect(extension.updateWorkerEnabled).toHaveBeenLastCalledWith("w1", false);
        } finally {
            globalThis.document = originalDocument;
        }
    });
});
