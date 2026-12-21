/**
 * Show a status in words, not only as a colour: the dot's tooltip, its
 * accessible name and, on worker cards, the short status word next to it.
 */
export function setStatusLabel(dot, text) {
    if (!dot) {
        return;
    }
    dot.title = text;
    dot.setAttribute?.("aria-label", text);
    const id = typeof dot.id === "string" && dot.id.startsWith("status-") ? dot.id.slice("status-".length) : null;
    const word = id ? document.getElementById?.(`status-text-${id}`) : null;
    if (word) {
        word.textContent = text;
    }
}
