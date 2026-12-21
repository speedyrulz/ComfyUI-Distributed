// A small stand-in for the browser DOM, enough for the panel's own code:
// elements with ids, classes, attributes, children, simple selectors and focus.
// Tests install it with installFakeDom() and restore the real globals after.

function toDataKey(name) {
    return name.slice(5).replace(/-([a-z])/g, (_, letter) => letter.toUpperCase());
}

function parseSimple(selector) {
    const parts = { tag: null, id: null, classes: [], attrs: [] };
    const re = /([a-zA-Z][\w-]*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:=["']?([^"'\]]*)["']?)?\]/g;
    let match;
    while ((match = re.exec(selector))) {
        if (match[1]) parts.tag = match[1].toUpperCase();
        else if (match[2]) parts.id = match[2];
        else if (match[3]) parts.classes.push(match[3]);
        else parts.attrs.push([match[4], match[5]]);
    }
    return parts;
}

function matchesSimple(element, selector) {
    const parts = parseSimple(selector);
    if (parts.tag && element.tagName !== parts.tag) return false;
    if (parts.id && element.id !== parts.id) return false;
    if (parts.classes.some((name) => !element.classList.contains(name))) return false;
    return parts.attrs.every(([name, value]) => {
        const actual = element.getAttribute(name);
        return value === undefined ? actual !== null : actual === value;
    });
}

function matches(element, selector) {
    return selector.split(",").some((group) => {
        const chain = group.trim().split(/\s+/);
        if (!matchesSimple(element, chain.at(-1))) return false;
        let ancestor = element.parentNode;
        for (let i = chain.length - 2; i >= 0; i--) {
            while (ancestor && !(ancestor.tagName && matchesSimple(ancestor, chain[i]))) {
                ancestor = ancestor.parentNode;
            }
            if (!ancestor) return false;
            ancestor = ancestor.parentNode;
        }
        return true;
    });
}

export function installFakeDom() {
    const saved = { document: globalThis.document, window: globalThis.window };
    const ids = new Map();
    const docListeners = {};

    const makeElement = (tagName) => {
        const classes = new Set();
        const attributes = new Map();
        const listeners = {};
        let ownText = "";
        let id = "";
        const element = {
            tagName: String(tagName).toUpperCase(),
            children: [],
            parentNode: null,
            dataset: {},
            style: {},
            value: "",
            disabled: false,
            checked: false,
            classList: {
                add: (...names) => names.forEach((name) => classes.add(name)),
                remove: (...names) => names.forEach((name) => classes.delete(name)),
                toggle: (name, force) => {
                    const on = force === undefined ? !classes.has(name) : Boolean(force);
                    if (on) classes.add(name); else classes.delete(name);
                    return on;
                },
                contains: (name) => classes.has(name),
                [Symbol.iterator]: () => classes[Symbol.iterator](),
            },
            get id() { return id; },
            set id(value) {
                if (id && ids.get(id) === element) ids.delete(id);
                id = String(value);
                if (id) ids.set(id, element);
            },
            get firstChild() { return element.children[0] || null; },
            get className() { return [...classes].join(" "); },
            set className(value) { classes.clear(); String(value).split(/\s+/).filter(Boolean).forEach((name) => classes.add(name)); },
            get textContent() { return ownText + element.children.map((child) => child.textContent).join(""); },
            set textContent(value) { element.children.slice().forEach((child) => child.remove()); ownText = String(value ?? ""); },
            get innerHTML() { return ownText; },
            set innerHTML(value) {
                element.textContent = "";
                ownText = String(value ?? "");
                // Markup is kept as text; an <svg> gets a child so code can find and style it.
                if (/^\s*<svg[\s>]/.test(ownText)) element.appendChild(makeElement("svg"));
            },
            get isConnected() {
                let node = element;
                while (node.parentNode) node = node.parentNode;
                return node === document.body;
            },
            setAttribute(name, value) {
                if (name === "id") { element.id = value; return; }
                if (name.startsWith("data-")) element.dataset[toDataKey(name)] = String(value);
                attributes.set(name, String(value));
            },
            getAttribute(name) {
                if (name === "id") return id || null;
                if (name === "class") return element.className || null;
                if (name === "tabindex" && element.tabIndex !== undefined) return String(element.tabIndex);
                if (name.startsWith("data-")) return element.dataset[toDataKey(name)] ?? null;
                return attributes.has(name) ? attributes.get(name) : null;
            },
            hasAttribute(name) { return element.getAttribute(name) !== null; },
            removeAttribute(name) { attributes.delete(name); },
            appendChild(child) {
                child.parentNode?.children && child.remove();
                element.children.push(child);
                child.parentNode = element;
                return child;
            },
            append(...nodes) {
                nodes.forEach((node) => {
                    if (typeof node === "string") ownText += node; else element.appendChild(node);
                });
            },
            prepend(child) {
                child.parentNode?.children && child.remove();
                element.children.unshift(child);
                child.parentNode = element;
            },
            remove() {
                const parent = element.parentNode;
                if (!parent) return;
                parent.children.splice(parent.children.indexOf(element), 1);
                element.parentNode = null;
            },
            replaceWith(other) {
                const parent = element.parentNode;
                if (!parent) return;
                other.parentNode?.children && other.remove();
                parent.children.splice(parent.children.indexOf(element), 1, other);
                other.parentNode = parent;
                element.parentNode = null;
            },
            contains(other) {
                for (let node = other; node; node = node.parentNode) if (node === element) return true;
                return false;
            },
            matches(selector) { return matches(element, selector); },
            closest(selector) {
                for (let node = element; node && node.tagName; node = node.parentNode) {
                    if (matches(node, selector)) return node;
                }
                return null;
            },
            querySelectorAll(selector) {
                const found = [];
                const walk = (node) => node.children.forEach((child) => {
                    if (matches(child, selector)) found.push(child);
                    walk(child);
                });
                walk(element);
                return found;
            },
            querySelector(selector) { return element.querySelectorAll(selector)[0] || null; },
            addEventListener(type, handler) { (listeners[type] ||= []).push(handler); },
            removeEventListener(type, handler) {
                listeners[type] = (listeners[type] || []).filter((fn) => fn !== handler);
            },
            dispatch(type, event = {}) {
                const full = { target: element, preventDefault() { this.defaultPrevented = true; }, stopPropagation() {}, ...event };
                (listeners[type] || []).forEach((fn) => fn(full));
                const handler = element[`on${type}`];
                if (typeof handler === "function") handler.call(element, full);
                return full;
            },
            click() { return element.dispatch("click"); },
            focus() { document.activeElement = element; },
            blur() { if (document.activeElement === element) document.activeElement = document.body; },
            getBoundingClientRect: () => ({ top: 0, left: 0, bottom: 0, right: 0, width: 0, height: 0 }),
        };
        return element;
    };

    const document = {
        hidden: false,
        createElement: makeElement,
        getElementById: (value) => {
            const element = ids.get(value);
            return element && element.isConnected ? element : null;
        },
        querySelector: (selector) => document.body.querySelector(selector),
        querySelectorAll: (selector) => document.body.querySelectorAll(selector),
        addEventListener(type, handler) { (docListeners[type] ||= []).push(handler); },
        removeEventListener(type, handler) {
            docListeners[type] = (docListeners[type] || []).filter((fn) => fn !== handler);
        },
        listeners: docListeners,
        head: null,
        body: null,
        documentElement: null,
        activeElement: null,
    };
    document.body = makeElement("body");
    document.head = makeElement("head");
    document.documentElement = makeElement("html");
    document.activeElement = document.body;

    globalThis.document = document;
    globalThis.window = {
        location: { origin: "http://127.0.0.1:8188", hostname: "127.0.0.1", port: "8188", protocol: "http:" },
        dispatchEvent() {},
        matchMedia: () => ({ matches: false }),
    };

    return {
        document,
        restore() {
            globalThis.document = saved.document;
            globalThis.window = saved.window;
        },
    };
}
